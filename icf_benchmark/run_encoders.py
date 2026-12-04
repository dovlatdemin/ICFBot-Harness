"""Run the three ICF representation metrics and save plots and raw scores."""

import argparse
import csv
import gc
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


MODELS = (
    ("E5-small", "intfloat/multilingual-e5-small", "query: "),
    ("E5-base", "intfloat/multilingual-e5-base", "query: "),
    ("RuBERT-tiny-turbo", "sergeyzh/rubert-tiny-turbo", ""),
    ("RoSBERTa", "ai-forever/ru-en-RoSBERTa", "classification: "),
    ("BGE-M3", "BAAI/bge-m3", ""),
)
HERE = Path(globals().get("__file__", "run_encoders.py")).resolve().parent


def load_input():
    if "KAGGLE_INPUT" in globals():
        return KAGGLE_INPUT
    return tuple(
        [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]
        for name in ("representation_synthetic_300.jsonl", "representation_icf_reference.jsonl")
    )


def evaluate(cases, references, vectors):
    def cosine(left, right):
        score = float(vectors[left] @ vectors[right])
        return min(1.0, max(-1.0, score))

    by_code = defaultdict(list)
    for case in cases:
        by_code[case["icf_code"]].append(case)

    details, categories = [], []
    for ref in references:
        code = ref["code"]
        definition = ref["description"]
        group = []
        for case in by_code[code]:
            query = case["description_ru"]
            positive = cosine(query, definition)
            negative, wrong_code = max(
                (cosine(query, item["description"]), item["code"])
                for item in ref["exclusions"]
            )
            group.append({"id": case["id"], "code": code, "nearest_exclusion": wrong_code,
                          "positive_cosine": positive, "negative_cosine": negative,
                          "margin": positive - negative})
        descriptions = [definition, *(case["description_ru"] for case in by_code[code])]
        scaled = [(1 + cosine(left, right)) / 2 for left, right in combinations(descriptions, 2)]
        compactness = math.exp(sum(map(math.log, scaled)) / len(scaled)) if all(scaled) else 0.0
        categories.append({"code": code, "margin": min(row["margin"] for row in group),
                           "compactness": compactness})
        details.extend(group)

    passed = sum(row["margin"] > 0 for row in categories)
    return {
        "strict_categories": passed,
        "strict_rate": passed / len(categories),
        "median_margin": median(row["margin"] for row in categories),
        "compactness": float(np.mean([row["compactness"] for row in categories])),
    }, categories, details


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output, metrics, category_scores):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    labels = [result["model"] for result in metrics]
    colors = ["#126b66", "#527aa1", "#76768d", "#967653", "#926b85"][:len(labels)]
    fields = (("strict_rate", "Строгое разделение", "%", 100),
              ("median_margin", "Медианный разрыв", "", 1),
              ("compactness", "Компактность", "", 1))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for i, (axis, (key, title, suffix, scale)) in enumerate(zip(axes, fields)):
        values = [row[key] * scale for row in metrics]
        bars = axis.barh(labels, values, color=colors)
        axis.invert_yaxis()
        axis.set_title(title, loc="left", pad=12)
        axis.grid(axis="x", alpha=.15)
        axis.set_axisbelow(True)
        if i:
            axis.tick_params(axis="y", labelleft=False)
        if key == "strict_rate":
            axis.set_xlim(0, 115)
            axis.set_xticks([0, 25, 50, 75, 100])
        elif key == "compactness":
            axis.set_xlim(0, 1.15)
            axis.set_xticks([0, .25, .5, .75, 1])
        else:
            axis.axvline(0, color="#444", linewidth=.8)
            axis.margins(x=.30)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        decimals = 1 if suffix else (4 if key == "median_margin" else 3)
        axis.bar_label(bars, labels=[f"{v:.{decimals}f}{suffix}" for v in values], padding=4)
    fig.suptitle("Сравнение энкодеров на МКФ · 60 категорий и 300 описаний", fontsize=16)
    fig.savefig(output / "encoder_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
    positions = np.arange(len(labels))
    rng = np.random.default_rng(42)
    for position, label, color in zip(positions, labels, colors):
        margins = [row["margin"] for row in category_scores if row["model"] == label]
        axis.scatter(margins, position + rng.uniform(-.16, .16, len(margins)),
                     color=color, s=22, alpha=.62, linewidths=0)
        med = median(margins)
        axis.vlines(med, position - .26, position + .26, color="#171717", linewidth=2)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.axvline(0, color="#606060", linestyle="--", linewidth=1)
    axis.set_title("Разрыв по самому трудному запросу каждой категории", loc="left", pad=12)
    axis.set_xlabel("Сходство с правильным кодом минус сходство с ближайшим исключением")
    axis.grid(axis="x", alpha=.15)
    fig.savefig(output / "category_margins.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    import torch
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer, __version__ as st_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(globals().get(
        "KAGGLE_OUTPUT", HERE.parent / "results" / "icf_encoders")))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--models", nargs="+", choices=[name for name, _, _ in MODELS])
    args, _ = parser.parse_known_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases, references = load_input()
    assert len(cases) == 300 and len(references) == 60
    texts = list(dict.fromkeys(
        [case["description_ru"] for case in cases]
        + [item["description"] for ref in references for item in [ref, *ref["exclusions"]]]
    ))
    torch.set_float32_matmul_precision("highest")
    hardware = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"Device: {hardware}; torch {torch.__version__}; sentence-transformers {st_version}", flush=True)
    api = HfApi()
    metrics, category_scores, query_scores = [], [], []
    for label, model_id, prefix in MODELS:
        if args.models and label not in args.models:
            continue
        revision = api.model_info(model_id).sha
        print(f"Encoding {len(texts)} texts: {model_id} @ {revision}", flush=True)
        # The official BGE-M3 repository supplies PyTorch weights, without safetensors.
        model = SentenceTransformer(model_id, revision=revision, device=args.device,
                                    model_kwargs={"use_safetensors": label != "BGE-M3"})
        model.max_seq_length = 256
        lengths = model.tokenizer([prefix + text for text in texts], truncation=False,
                                  return_length=True)["length"]
        if max(lengths) > model.max_seq_length:
            raise ValueError(f"{model_id}: a text would exceed the benchmark's token limit")
        embeddings = model.encode(texts, prompt=prefix, batch_size=24,
                                  normalize_embeddings=False, show_progress_bar=False)
        embeddings = embeddings.astype(np.float64)
        norms = np.linalg.norm(embeddings, axis=1)
        bad = np.flatnonzero(~np.isfinite(norms) | (norms == 0))
        if bad.size:
            raise ValueError(f"{model_id}: invalid embeddings at input indices {bad.tolist()}")
        vectors = dict(zip(texts, embeddings / norms[:, None], strict=True))
        score, categories, details = evaluate(cases, references, vectors)
        metrics.append({"model": label, **score, "dimensions": embeddings.shape[1],
                        "model_id": model_id, "revision": revision, "device": hardware})
        category_scores.extend({"model": label, **row} for row in categories)
        query_scores.extend({"model": label, **row} for row in details)
        metrics.sort(key=lambda row: (row["strict_rate"], row["median_margin"]), reverse=True)
        write_csv(args.output / "metrics.csv", metrics)
        write_csv(args.output / "category_scores.csv", category_scores)
        write_csv(args.output / "query_scores.csv", query_scores)
        print(label, score, flush=True)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    plot(args.output, metrics, category_scores)


if __name__ == "__main__":
    main()
