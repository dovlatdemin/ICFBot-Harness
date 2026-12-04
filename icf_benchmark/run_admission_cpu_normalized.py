"""Compare raw and normalized admission queries on five CPU retrieval pipelines."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from run_admission_benchmark import first_rank, read_inputs, rrf

CUTS = (10, 20, 30)
MODELS = {
    "MiniLM + BM25": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
    "E5-small + BM25": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
}


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot(path, metrics, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original = [row for row in metrics if row["tier"] == "required" and row["query"] == "original"]
    normalized = {row["experiment"]: row for row in metrics
                  if row["tier"] == "required" and row["query"] == "normalized"}
    y = np.arange(len(original))
    fig, axis = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    key = f"hit_at_{k}"
    for label, records, offset, color in (
        ("Исходный текст", original, -.18, "#4C79A0"),
        ("Нормализованный текст", [normalized[row["experiment"]] for row in original], .18, "#1E746D"),
    ):
        scores = [100 * row[key] for row in records]
        bars = axis.barh(y + offset, scores, height=.32, label=label, color=color)
        axis.bar_label(bars, labels=[f"{value:.1f}%" for value in scores], padding=4)
    axis.set_yticks(y, [row["experiment"] for row in original])
    axis.invert_yaxis()
    axis.set_xlim(0, 110)
    axis.set_xticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=.2)
    axis.legend(loc="lower right", frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(f"Hit Rate@{k} на CPU · {original[0]['n']} обязательных примеров", loc="left")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args):
    import snowballstemmer
    import torch
    from huggingface_hub import HfApi
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer

    start = perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rows, cards, release = read_inputs(args.dataset, args.tree)
    queries = [row for row in rows if row["tier"] != "exclude"]
    codes, documents = list(cards), list(cards.values())
    original = [" ".join(row["text"].split()) for row in queries]
    normalized = [" ".join(row["normalized_text"].split()) for row in queries]
    if not all(normalized):
        raise ValueError("Empty normalized text in the benchmark")
    pool = list(dict.fromkeys(original + normalized))
    stemmer = snowballstemmer.stemmer("russian")

    def tokens(text):
        return stemmer.stemWords(re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е")))

    def sparse_order(scores):
        return [i for i in np.argsort(-scores, kind="stable")[:60] if scores[i] > 0]

    bm25 = BM25Okapi([tokens(text) for text in documents])
    lexical = [sparse_order(bm25.get_scores(tokens(query))) for query in pool]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    index = vectorizer.fit_transform(documents)
    char_scores = (vectorizer.transform(pool) @ index.T).toarray()
    character = [sparse_order(scores) for scores in char_scores]
    rankings = {
        "BM25": [row[:30] for row in lexical],
        "Символьный TF-IDF": [row[:30] for row in character],
        "BM25 + символьный TF-IDF": [rrf(a, b) for a, b in zip(lexical, character, strict=True)],
    }
    api = HfApi()
    revisions = {}
    timings = {}
    for label, (model_id, query_prefix, doc_prefix) in MODELS.items():
        revision = api.model_info(model_id).sha
        revisions[model_id] = revision
        print(f"CPU encoding: {label} ({revision})", flush=True)
        started = perf_counter()
        model = SentenceTransformer(model_id, revision=revision, device="cpu")
        model.max_seq_length = min(512, model.max_seq_length)
        ready = perf_counter()
        options = dict(batch_size=24, normalize_embeddings=True, show_progress_bar=False)
        documents_encoded = model.encode(documents, prompt=doc_prefix, **options)
        indexed = perf_counter()
        queries_encoded = model.encode(pool, prompt=query_prefix, **options)
        scores = queries_encoded @ documents_encoded.T
        if not np.isfinite(scores).all():
            raise ValueError(f"{label}: invalid cosine scores")
        dense = np.argsort(-scores, axis=1, kind="stable")[:, :60]
        rankings[label] = [rrf(a, b) for a, b in zip(dense, lexical, strict=True)]
        timings[label] = {"load_s": ready - started, "index_s": indexed - ready,
                          "query_batch_and_fusion_s": perf_counter() - indexed}
        del model

    details, metrics, changes = [], [], []
    for name, run_rankings in rankings.items():
        by_text = {query: [codes[i] for i in ranking]
                   for query, ranking in zip(pool, run_rankings, strict=True)}
        row_modes = {}
        for variant, inputs in (("original", original), ("normalized", normalized)):
            group = []
            for row, query in zip(queries, inputs, strict=True):
                tier = row["tier"]
                gold = set(row[f"{tier}_icf_codes"])
                candidates = by_text[query]
                rank = first_rank(candidates, gold)
                result = {"experiment": name, "query": variant, "line": row["line"],
                          "document_id": row["document_id"], "tier": tier,
                          "gold": " ".join(sorted(gold)), "first_exact_rank": rank,
                          "candidates": " ".join(candidates)}
                result.update({f"hit_at_{k}": int(rank is not None and rank <= k) for k in CUTS})
                group.append(result)
            details.extend(group)
            row_modes[variant] = group
            for tier in ("required", "optional"):
                subset = [row for row in group if row["tier"] == tier]
                metrics.append({"experiment": name, "query": variant, "tier": tier, "n": len(subset),
                                **{f"hit_at_{k}": sum(row[f"hit_at_{k}"] for row in subset) / len(subset)
                                   for k in CUTS}})
        for tier in ("required", "optional"):
            pairs = [(old, new) for old, new in zip(row_modes["original"], row_modes["normalized"], strict=True)
                     if old["tier"] == tier]
            for k in CUTS:
                key = f"hit_at_{k}"
                gained = sum(old[key] < new[key] for old, new in pairs)
                lost = sum(old[key] > new[key] for old, new in pairs)
                changes.append({"experiment": name, "tier": tier, "k": k, "n": len(pairs),
                                "gained": gained, "lost": lost, "delta_pp": 100 * (gained - lost) / len(pairs)})

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "metrics.csv", metrics)
    write_csv(args.output / "per_query.csv", details)
    write_csv(args.output / "normalization_delta.csv", changes)
    charts = args.output / "charts"
    charts.mkdir(exist_ok=True)
    for k in CUTS:
        plot(charts / f"hit_at_{k}.png", metrics, k)
    metadata = {"device": "cpu", "threads": args.threads, "seconds": perf_counter() - start,
                "release": release, "index_codes": len(codes), "unique_query_texts": len(pool),
                "tiers": dict(Counter(row["tier"] for row in rows)), "revisions": revisions,
                "timings": timings, "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest()}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed {len(rankings)} pipelines × 2 query variants in {metadata['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", default=4, type=int)
    run(parser.parse_args())
