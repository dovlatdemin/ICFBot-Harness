import io
import re
from functools import lru_cache
from pathlib import Path

import pymupdf
from PIL import Image
from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter
from tesserocr import PyTessBaseAPI

DATA = Path(__file__).parent / "tessdata"
FIELD = re.compile(r"(?im)^([ \t]*(?:пациент(?:ка)?|врач|фио|больница|клиника|медучреждение)[ \t]*:[ \t]*)([^\n;,]+)")
HOSPITAL = re.compile(r'(?:[Бб]ольница|[Кк]линика|ГКБ|ЦРБ)\s*(?:№\s*\d+|«[^»\n]+»)')
NAME = re.compile(r"(?:[А-ЯЁ]\.\s*){1,2}[А-ЯЁ][А-Яа-яЁё-]+|[А-ЯЁ][А-Яа-яЁё-]+(?:[ \t]+(?:[А-ЯЁ][А-Яа-яЁё-]+|[А-ЯЁ]\.)){0,2}")

HORIZONTAL = r"[^\S\r\n]"
CAPITALIZED = r"[А-ЯЁ][А-Яа-яЁё]{1,}(?:[-‑][А-ЯЁа-яё][А-Яа-яЁё]+)*"
INITIAL = r"(?:[А-ЯЁ]{2}(?=\.{2})|[А-Яа-яЁё])\.+"
PERSON = (
    rf"(?:(?:{CAPITALIZED}{HORIZONTAL}+){{1,3}}{INITIAL}(?:{HORIZONTAL}*{INITIAL})?"
    rf"|{INITIAL}{HORIZONTAL}*(?:{INITIAL}{HORIZONTAL}*)?{CAPITALIZED}"
    rf"|{CAPITALIZED}(?:{HORIZONTAL}+{CAPITALIZED}){{0,2}})"
)
FIO = rf"ф\.?{HORIZONTAL}*и\.?{HORIZONTAL}*о\b\.?"
SEPARATOR = rf"{HORIZONTAL}*[:：=—–-]{HORIZONTAL}*"
SIGNATURE = rf"{HORIZONTAL}*(?:_+{HORIZONTAL}*[/\\]?|[/\\])?{HORIZONTAL}*"
FIO_BEFORE_DATE = re.compile(
    rf"(?i)\b{FIO}(?:{HORIZONTAL}+[а-яё]+)?{HORIZONTAL}*[:：]+{HORIZONTAL}*"
    rf"(?P<value>[А-ЯЁ][^\r\n:;]*?){HORIZONTAL}+(?=дата{HORIZONTAL}+проведения\b)"
)
PERSON_FIELD = re.compile(
    rf"\b(?i:{FIO}(?:{HORIZONTAL}+[а-яё]+(?={HORIZONTAL}*[:：]))?(?:{SEPARATOR})?"
    rf"|(?:пациент(?:ка)?|(?:лечащий{HORIZONTAL}+)?врач|"
    rf"зав(?:\.|едующ(?:ий|ая)){HORIZONTAL}+отделением){SEPARATOR}"
    rf"|врач(?={HORIZONTAL}+[А-ЯЁ]\.)){SIGNATURE}(?P<value>{PERSON})(?![А-Яа-яЁё])"
)
PERSON_FIELD_END = re.compile(
    r"(?i)\b(?:дата|возраст|пол|диагноз|врач|отделение|клиника|больница|"
    r"снилс|паспорт|полис|телефон|адрес|шкала|индекс|проба|мрт|кт)\b"
)
CLINIC_FIELD = re.compile(
    rf"(?im)^{HORIZONTAL}*(?:больница|клиника|медучреждение|"
    rf"медицинская{HORIZONTAL}+организация|учреждение){SEPARATOR}(?P<value>[^,;\r\n]+)"
)
CLINIC_MENTION = re.compile(
    rf"\b(?:(?:ГКБ|ЦРБ|ГБУЗ|ФГБУ){HORIZONTAL}*№{HORIZONTAL}*\d+"
    rf"|[А-ЯЁ][а-яё-]+{HORIZONTAL}+(?:больница|ЦРБ)\b"
    rf"|(?:[Бб]ольница|[Кк]линика|ГБУЗ[А-ЯЁ]*|ФГБУ|ФГБОУ|ГКБ|ЦРБ|"
    rf"[Мм]едицинский{HORIZONTAL}+центр|[Цц]ентр{HORIZONTAL}+реабилитации)"
    rf"{HORIZONTAL}*(?:№{HORIZONTAL}*\d+|«[^»\r\n]+»|\"[^\"\r\n]+\"))"
)
MEDICAL_ORG = re.compile(r"больниц|клиник|медицин|госпитал[ьяею]|ГБУЗ|ФГБУ|ГКБ|ЦРБ|центр\s+реабилитац", re.I)
EPONYM = re.compile(
    rf"(?i:\b(?:шкал[аеуы]|индекс(?:а|е|у)?|проб[аеуы]){HORIZONTAL}+)"
    r"(?:Глазго|Бартел(?:а)?|Рэнкин(?:а)?|Ромберг(?:а)?)\b", re.I
)
MASK_LABEL = re.compile(r"\[(?:ИМЯ|КЛИНИКА|ДАТА_РОЖДЕНИЯ|ТЕЛЕФОН|ПОЧТА|АДРЕС|ИД)_\d+\]")
CLINICAL_DATE = r"(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2})"
VALUE_RULES = (
    ("ДАТА_РОЖДЕНИЯ", rf"\b(?:дата{HORIZONTAL}+рожд(?:ения)?\.?|д[ .]*р\.?){SEPARATOR}(?P<value>{CLINICAL_DATE})\b"),
    ("ДАТА_РОЖДЕНИЯ", rf"\b(?P<value>{CLINICAL_DATE}){HORIZONTAL}*(?:г\.?{HORIZONTAL}*р\.|года{HORIZONTAL}+рождения)"),
    ("ИД", rf"\b(?:истори[яи]{HORIZONTAL}+болезни|мед(?:ицинская|\.)?{HORIZONTAL}*карта|пациент(?:ка)?){HORIZONTAL}*(?:№|номер){HORIZONTAL}*[:：]?{HORIZONTAL}*(?P<value>\d+(?:[-/]\d+)*)\b"),
    ("ИД", rf"\bснилс{HORIZONTAL}*[:：№]?{HORIZONTAL}*(?P<value>\d{{3}}[- ]?\d{{3}}[- ]?\d{{3}}[ -]?\d{{2}})\b"),
    ("ИД", rf"\bполис(?:{HORIZONTAL}+(?:ОМС|ДМС))?(?:{SEPARATOR}|{HORIZONTAL}*№?{HORIZONTAL}*)(?P<value>(?:серия{HORIZONTAL}+[А-ЯЁA-Z0-9-]+{HORIZONTAL}*[№:]{HORIZONTAL}*)?\d{{6,20}})\b"),
    ("ИД", rf"\bпаспорт(?:{HORIZONTAL}+серия)?{HORIZONTAL}*[:：№]?{HORIZONTAL}*(?P<value>\d{{2}}{HORIZONTAL}*\d{{2}}{HORIZONTAL}*[№-]?{HORIZONTAL}*\d{{6}})\b"),
    ("ТЕЛЕФОН", rf"\b(?:контактный{HORIZONTAL}+телефон|телефон|тел\.?)(?:{SEPARATOR}|{HORIZONTAL}+)(?P<value>(?:\+?\d{HORIZONTAL}*)?(?:\(\d{{3,5}}\)|\d{{2,5}})[ -]?\d{{2,4}}(?:[ -]?\d{{2,4}}){{1,3}})(?![\d.,]\d)"),
    ("ТЕЛЕФОН", rf"(?<![\w+])(?P<value>\+7{HORIZONTAL}*(?:\(\d{{3}}\)|\d{{3}})[ -]?\d{{3}}[ -]?\d{{2}}[ -]?\d{{2}})(?!\d)"),
    ("ПОЧТА", r"(?P<value>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"),
    ("АДРЕС", rf"\b(?:адрес(?:{HORIZONTAL}+(?:проживания|регистрации))?|место{HORIZONTAL}+регистрации){SEPARATOR}(?P<value>[^;\r\n]+)"),
)
VALUE_RULES = tuple((kind, re.compile(pattern, re.I)) for kind, pattern in VALUE_RULES)


@lru_cache(maxsize=1)
def ner():
    return Segmenter(), NewsNERTagger(NewsEmbedding())


def rule_spans(text):
    for match in FIO_BEFORE_DATE.finditer(text):
        yield *match.span("value"), "ИМЯ"
    for match in PERSON_FIELD.finditer(text):
        start, end = match.span("value")
        next_field = PERSON_FIELD_END.search(text, start, end)
        if next_field:
            end = next_field.start()
        value = text[start:end].rstrip()
        if value:
            yield start, start + len(value), "ИМЯ"
    for match in CLINIC_FIELD.finditer(text):
        value = match["value"].rstrip()
        if value and value[0] not in ("[", "_"):
            yield match.start("value"), match.start("value") + len(value), "КЛИНИКА"
    for match in CLINIC_MENTION.finditer(text):
        yield *match.span(), "КЛИНИКА"
    for kind, pattern in VALUE_RULES:
        for match in pattern.finditer(text):
            value = match["value"].rstrip()
            if value and value[0] not in ("[", "_"):
                yield match.start("value"), match.start("value") + len(value), kind


def masking_spans(text, *, use_rules=True, use_ner=True):
    review_labels = tuple(m.span() for m in MASK_LABEL.finditer(text))
    spans = list(rule_spans(text)) if use_rules else []
    spans = [span for span in spans
             if not any(span[0] < end and start < span[1] for start, end in review_labels)]
    if use_ner:
        seg, tag = ner()
        # Keep offsets and prevent existing labels from affecting Natasha's predictions.
        doc = Doc(MASK_LABEL.sub(lambda m: " " * len(m[0]), text))
        doc.segment(seg)
        doc.tag_ner(tag)
        explicit = tuple(spans)
        eponyms = tuple(m.span() for m in EPONYM.finditer(text))
        for s in doc.spans:
            if any(s.start < end and start < s.stop for start, end, _ in explicit):
                continue
            if s.type == "PER" and not any(s.start < end and start < s.stop for start, end in eponyms):
                spans.append((s.start, s.stop, "ИМЯ"))
            elif s.type == "ORG" and MEDICAL_ORG.search(s.text):
                spans.append((s.start, s.stop, "КЛИНИКА"))
    merged = []
    for start, end, kind in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end, kind])
    return [tuple(span) for span in merged]


def mask(text, mapping, use_ner=True):
    merged = masking_spans(text, use_ner=use_ner)
    for start,end,kind in reversed(merged):
        original = text[start:end]
        token = mapping.setdefault(original, f"[{kind}_{len(mapping)+1}]")
        text = text[:start]+token+text[end:]
    return text


def extract(data, pdf=False):
    def read(api, image):
        if image.width * image.height > 20_000_000:
            raise ValueError("Слишком большое изображение")
        api.SetImage(image.convert("RGB"))
        result = api.GetUTF8Text().strip()
        if not result:
            raise ValueError("OCR вернул пустую страницу")
        return result

    with PyTessBaseAPI(path=str(DATA), lang="rus+eng") as api:
        if not pdf:
            with Image.open(io.BytesIO(data)) as im:
                return read(api, im)
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or not 1 <= len(doc) <= 30:
                raise ValueError("Закрытый PDF или превышен лимит страниц")
            pages = []
            for page in doc:
                if page.rect.get_area() * (200/72)**2 > 20_000_000:
                    raise ValueError("Слишком большая страница")
                pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB, alpha=False)
                pages.append(read(api, Image.frombytes("RGB", (pix.width,pix.height), pix.samples)))
            return "\n".join(pages)

