"""Local upload decoding and masking. This module makes no network calls."""
import json
from pathlib import Path

from pipeline import extract, mask

MAX_BYTES = 20_000_000
MAX_TEXT = 60_000
LABELS = {
    "patient": "Пациент", "patient_name": "Пациент", "full_name": "ФИО",
    "doctor": "Врач", "doctor_name": "Врач", "hospital": "Больница",
    "clinic": "Клиника", "facility": "Медучреждение",
    "пациент": "Пациент", "врач": "Врач", "фио": "ФИО",
    "больница": "Больница", "клиника": "Клиника",
}
METADATA = {"file", "filename", "file_name", "path", "file_path", "url", "source_url"}


def json_lines(value, label=None):
    if isinstance(value, dict):
        for key, child in value.items():
            name = key.casefold().strip()
            if name not in METADATA:
                yield from json_lines(child, LABELS.get(name, label))
    elif isinstance(value, list):
        for child in value:
            yield from json_lines(child, label)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        if text:
            for line in text.splitlines():
                yield f"{label}: {line}" if label else line


def decode_file(name, data):
    extension = Path(name).suffix.lower()
    if extension == ".json":
        return "\n".join(json_lines(json.loads(data.decode("utf-8-sig"))))
    if extension == ".txt":
        return data.decode("utf-8-sig")
    if extension in {".png", ".jpg", ".jpeg", ".pdf"}:
        return extract(data, pdf=extension == ".pdf")
    raise ValueError("Неподдерживаемый формат файла")


def redact(text, mapping):
    text = text.strip()
    if not text or len(text) > MAX_TEXT:
        raise ValueError("Введите от 1 до 60 000 символов")
    return mask(text, mapping)


def prepare(text, files, mapping):
    if sum(len(data) for _, data in files) > MAX_BYTES:
        raise ValueError("Общий лимит вложений — 20 МБ")
    parts = [text]
    for name, data in files:
        decoded = decode_file(name, data).strip()
        if not decoded:
            raise ValueError("В одном из файлов отсутствует текст")
        parts.append(decoded)
    return redact("\n\n".join(parts), mapping)
