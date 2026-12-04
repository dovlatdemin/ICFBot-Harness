"""Извлекает текст раздела о состоянии при поступлении из локальных выписок."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_SOURCE = Path(r"D:\История\История\EFFEGOR\JSON")
OUTPUT_PATH = Path(__file__).resolve().parent / "bench_data" / "admission_sections.jsonl"
SECTION_PREFIX = r"^[^\S\n]*(?:\d{1,2}[^\S\n]*[.)][^\S\n]*)?"
START = re.compile(SECTION_PREFIX + r"состояние\s+при\s+поступлении\b[^\S\n]*:?", re.I | re.M)
END = re.compile(
    SECTION_PREFIX + r"(?:медикаментозное\s+лечение|лечение\s+в\s+стационаре|"
    r"провед[её]нное\s+лечение|параметрический\s+лист|состояние\s+при\s+выписке)\b",
    re.I | re.M,
)


def extract_section(path: Path) -> tuple[str, str]:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    pages = document.get("pages") if isinstance(document, dict) else None
    if not isinstance(pages, list) or not all(
        isinstance(page, dict) and isinstance(page.get("text"), str) for page in pages
    ):
        return "", "invalid_document"

    # Joining pages keeps sections that continue across a page break intact.
    text = "\n".join(page["text"] for page in pages).replace("\r\n", "\n").replace("\r", "\n")
    start = START.search(text)
    if not start:
        return "", "heading_missing"

    end = END.search(text, start.end())
    if not end:
        return "", "end_missing"

    section = text[start.end():end.start()].strip()
    return section, "extracted" if section else "empty"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error("Не найдена папка с исходными JSON.")

    paths = sorted(
        (path for path in args.source.iterdir()
         if path.is_file() and path.suffix.casefold() == ".json" and "выписка" in path.name.casefold()),
        key=lambda path: (path.name.casefold(), path.name),
    )
    records = []
    counts = Counter()
    for ordinal, path in enumerate(paths, 1):
        try:
            section, status = extract_section(path)
        except (OSError, ValueError):
            counts["unreadable"] += 1
            continue
        counts[status] += 1
        if section:
            records.append({"document_id": f"discharge_{ordinal:03}", "text": section})

    print(f"Выписок: {len(paths)}. Извлечено: {counts['extracted']}. Пустых разделов: {counts['empty']}.")
    print(f"Без заголовка: {counts['heading_missing']}. Без границы: {counts['end_missing']}. "
          f"Ошибок чтения или структуры: {counts['unreadable'] + counts['invalid_document']}.")
    if not records:
        parser.exit(1, "Ни одного раздела не извлечено. Выходной файл не обновлён.\n")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                            dir=OUTPUT_PATH.parent, suffix=".tmp") as output:
        temp_path = Path(output.name)
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp_path.replace(OUTPUT_PATH)
    print(f"Результат сохранён: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
