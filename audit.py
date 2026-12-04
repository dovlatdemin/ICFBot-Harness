"""Audit a directory of already masked UTF-8 .txt files on explicit request."""
import argparse
import csv
import time
from pathlib import Path
from api import complete

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--send-to-deepseek",action="store_true",required=True)
    args = p.parse_args()
    out = Path("results")
    out.mkdir(exist_ok=True)
    with (out/"audit.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index","seconds","chars_per_second","review"])
        for i,path in enumerate(sorted(args.folder.glob("*.txt")),1):
            text = path.read_text(encoding="utf8")
            start = time.perf_counter()
            try:
                review = complete([{"role":"user","content":text}],audit=True)
            except Exception as exc:
                review = type(exc).__name__
            seconds = time.perf_counter()-start
            writer.writerow([i,seconds,len(text)/seconds,review])
