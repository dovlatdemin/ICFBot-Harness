"""Generate a paired Russian corpus and benchmark local stages."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import pandas as pd
import psutil
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from rapidfuzz.distance import Levenshtein
from pipeline import extract, mask

ROOT = Path("bench_data")


def generate(count):
    ROOT.mkdir(exist_ok=True)
    font_path = next(p for p in [Path("C:/Windows/Fonts/arial.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")] if p.exists())
    for i in range(count):
        person = ["Миронов Антон","Власова Мария","Соколов Павел"][i%3]
        hospital = f"Клиника «Рассвет {i+1}»"
        record = f"Пациент: {person}\nБольница: {hospital}\nОсмотр {i+1}. Оценка mRS {i%6}.\nХодьба с поддержкой."
        img = Image.new("RGB",(680,200),"white")
        ImageDraw.Draw(img).multiline_text((15,12),record,font=ImageFont.truetype(str(font_path),20+i%8),fill="black",spacing=6)
        img = img.filter(ImageFilter.GaussianBlur((i%5)*.18))
        base = ROOT / f"doc_{i:03}"
        img.save(base.with_suffix(".png"))
        img.save(base.with_suffix(".pdf"),resolution=120)
        base.with_suffix(".json").write_text(json.dumps([record,person,hospital],ensure_ascii=False),encoding="utf8")


def measure(path):
    ref, person, hospital = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    started = time.perf_counter()
    cpu = time.process_time()
    output = extract(path.read_bytes(),path.suffix==".pdf")
    elapsed = time.perf_counter()-started
    cpu_ocr = time.process_time()-cpu
    a,b = [" ".join(s.split()) for s in (ref,output)]
    rows = []
    for variant in ["rules","rules+Natasha"]:
        start = time.perf_counter()
        mapping = {}
        clean = mask(ref,mapping,variant!="rules")
        rows.append(dict(file=path.name,format=path.suffix,variant=variant,
                         CER=Levenshtein.distance(a,b)/len(a),
                         WER=Levenshtein.distance(a.split(),b.split())/len(a.split()),
                         OCR_s=elapsed,OCR_CPU_s=cpu_ocr,mask_s=time.perf_counter()-start,
                         recall=sum(value not in clean for value in (person,hospital))/2,
                         exact=clean==ref.replace(person,mapping.get(person,"?")).replace(hospital,mapping.get(hospital,"?")),
                         RSS_MiB=psutil.Process().memory_info().rss/2**20))
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--generate-only",action="store_true")
    args = parser.parse_args()
    if min(args.count,args.workers)<1:
        parser.error("count and workers must be positive")
    generate(args.count)
    if not args.generate_only:
        paths = [ROOT/f"doc_{i:03}.{ext}" for i in range(args.count) for ext in ["png","pdf"]]
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=min(args.workers,len(paths))) as pool:
            rows = [r for group in pool.map(measure,paths) for r in group]
        folder = Path("results")
        folder.mkdir(exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(folder/"metrics.csv",index=False)
        print(df.groupby(["format","variant"]).mean(numeric_only=True))
        print("Documents per second (whole pipeline):",len(paths)/(time.perf_counter()-start))
