"""Benchmark dense, lexical, hybrid and reranked ICF retrieval."""
import argparse
import csv
import gc
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

ENCODERS = (
    ("E5-base", "intfloat/multilingual-e5-base", "query: ", "passage: "),
    ("E5-small", "intfloat/multilingual-e5-small", "query: ", "passage: "),
    ("E5-large", "intfloat/multilingual-e5-large", "query: ", "passage: "),
    ("BGE-M3", "BAAI/bge-m3", "", ""),
    ("RuBERT-tiny", "sergeyzh/rubert-tiny-turbo", "", ""),
    ("RoSBERTa", "ai-forever/ru-en-RoSBERTa", "classification: ", "classification: "),
    ("MiniLM", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
)
RERANKERS = (
    ("BGE CE", "BAAI/bge-reranker-v2-m3"),
    ("mMARCO CE", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
)


def read_inputs(dataset, tree):
    rows = []
    for line, raw in enumerate(dataset.read_text(encoding="utf-8-sig").splitlines(), 1):
        row = json.loads(raw)
        row["line"] = line
        tier = row["tier"]
        required, optional = row["required_icf_codes"], row["optional_icf_codes"]
        if (tier not in ("required", "optional", "exclude") or
                bool(required) != (tier == "required") or
                (tier == "optional" and not optional) or
                (tier == "exclude" and optional)):
            raise ValueError(f"Invalid tiers/labels on line {line}")
        rows.append(row)

    data = json.loads(tree.read_text(encoding="utf-8-sig"))
    cards = {}
    for node in data["nodes"].values():
        code = node["code"]
        if not code:
            continue
        if code in cards:
            raise ValueError(f"Duplicate code: {code}")
        fields = [node["title"], node["description"]]
        for field in ("inclusions", "synonyms", "narrower_terms", "index_terms"):
            fields.extend(node[field])
        cards[code] = ". ".join(dict.fromkeys(x.strip().rstrip(".") for x in fields if x.strip()))
    missing = {c for row in rows for field in ("required_icf_codes", "optional_icf_codes")
               for c in row[field]} - cards.keys()
    if missing:
        raise ValueError(f"Gold codes missing from the index: {sorted(missing)}")
    return rows, dict(sorted(cards.items())), data["metadata"]["release_id"]


def first_rank(ranking, gold):
    return next((rank for rank, code in enumerate(ranking, 1) if code in gold), None)


def ranking_metrics(ranking, gold):
    rank = first_rank(ranking, gold)
    category_rank = first_rank([code[:4] for code in ranking], {code[:4] for code in gold})
    return {
        "hit_at_3": int(rank is not None and rank <= 3),
        "hit_at_5": int(rank is not None and rank <= 5),
        "mrr_at_5": 1 / rank if rank and rank <= 5 else 0,
        "category_hit_at_5": int(category_rank is not None and category_rank <= 5),
        "hit_at_30": int(rank is not None),
    }


def rrf(*rankings, length=30):
    scores = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0) + 1 / (60 + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))[:length]


class Models:
    def __init__(self, device):
        import torch
        from huggingface_hub import HfApi

        self.torch = torch
        self.device = device
        self.hub = HfApi()
        self.revisions = {}

    def revision(self, name):
        if name not in self.revisions:
            self.revisions[name] = self.hub.model_info(name).sha
        return self.revisions[name]

    def load(self, name, model_class, fp16=False):
        from transformers import AutoTokenizer

        revision = self.revision(name)
        print(f"Loading {name} @ {revision}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        dtype = self.torch.float16 if fp16 and self.device.startswith("cuda") else self.torch.float32
        model = model_class.from_pretrained(name, revision=revision, use_safetensors=True,
                                            dtype=dtype).to(self.device).eval()
        return tokenizer, model

    def clear(self):
        gc.collect()
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def rerank(self, tokenizer, model, queries, cards, pools):
        pairs = list(dict.fromkeys((query, index) for rankings in pools.values()
                                  for query, ranking in zip(queries, rankings) for index in ranking))
        scores = {}
        for start in range(0, len(pairs), 32):
            part = pairs[start:start + 32]
            batch = tokenizer([(query, cards[index]) for query, index in part],
                              padding=True, truncation="only_second", max_length=512,
                              return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                logits = model(**batch).logits.flatten().float().cpu().numpy()
            if len(logits) != len(part) or not np.isfinite(logits).all():
                raise ValueError("Invalid cross-encoder scores")
            scores.update(zip(part, logits))
        return {name: [sorted(ranking, key=lambda i: -scores[query, i])
                       for query, ranking in zip(queries, rankings)]
                for name, rankings in pools.items()}


def export(output, rows, runs, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def write_csv(name, records):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    details, metrics, review = [], [], []
    for name, rankings in runs.items():
        group = []
        for row, ranking in zip(rows, rankings, strict=True):
            tier = row["tier"]
            gold = set(row[f"{tier}_icf_codes"])
            item = {"experiment": name, "line": row["line"], "document_id": row["document_id"],
                    "tier": tier, "gold": " ".join(sorted(gold)),
                    "optional_codes": " ".join(row["optional_icf_codes"]),
                    "top_5": " ".join(ranking[:5]), "top_30": " ".join(ranking),
                    "first_exact_rank": first_rank(ranking, gold)}
            item.update(ranking_metrics(ranking, gold))
            group.append(item)
        details.extend(group)
        errors = [item for item in group if item["tier"] == "required" and not item["hit_at_5"]]
        random.Random(42).shuffle(errors)
        review.extend(errors[:15])
        for tier in ("required", "optional"):
            subset = [item for item in group if item["tier"] == tier]
            if not subset:
                continue
            keys = ranking_metrics([], {"b730"})
            metrics.append({"experiment": name, "tier": tier, "n": len(subset),
                            **{key: sum(item[key] for item in subset) / len(subset) for key in keys}})
    write_csv("metrics.csv", metrics)
    write_csv("per_query.csv", details)
    if review:
        write_csv("error_review.csv", review)
    (output / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    charts = output / "charts"
    charts.mkdir(exist_ok=True)
    colors = ("#1E746D", "#4C79A0", "#AE6344")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def chart(filename, title, tier, series):
        data = sorted((item for item in metrics if item["tier"] == tier),
                      key=lambda item: (-item[series[-1][0]], item["experiment"]))
        if not data:
            return
        fig, ax = plt.subplots(figsize=(11, max(4.5, len(data) * .34 + 1.4)), layout="constrained")
        y = np.arange(len(data))
        width = .77 / len(series)
        for i, (key, label) in enumerate(series):
            value = [item[key] * 100 for item in data]
            offset = y + (i - (len(series) - 1) / 2) * width
            bars = ax.barh(offset, value, height=width * .90, color=colors[i], label=label)
            ax.bar_label(bars, labels=[f"{x:.1f}%" for x in value], padding=3, fontsize=8)
        ax.set_yticks(y, [item["experiment"] for item in data])
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(f"{title}  ·  n={data[0]['n']}", loc="left", pad=12)
        if len(series) > 1:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.035), ncol=len(series), frameon=False)
        fig.savefig(charts / filename, dpi=180)
        plt.close(fig)

    chart("01_hit_at_3.png", "Точный Hit Rate@3", "required", [("hit_at_3", "Hit@3")])
    chart("02_hit_at_5.png", "Точный Hit Rate@5", "required", [("hit_at_5", "Hit@5")])
    chart("03_mrr_at_5.png", "MRR@5 × 100", "required", [("mrr_at_5", "MRR@5")])
    chart("04_category_hit_at_5.png", "Hit Rate@5 по категории МКФ", "required",
          [("category_hit_at_5", "Категория @5")])
    chart("05_optional.png", "Покрытие дополнительных кодов", "optional",
          [("hit_at_3", "Hit@3"), ("hit_at_5", "Hit@5"), ("category_hit_at_5", "Категория @5")])


def run(args):
    import torch
    from rank_bm25 import BM25Okapi
    import snowballstemmer
    from sentence_transformers import SentenceTransformer, __version__ as st_version
    from sklearn.feature_extraction.text import TfidfVectorizer
    from transformers import AutoModelForSequenceClassification

    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, cards, release = read_inputs(args.dataset, args.tree)
    rows = [row for row in all_rows if row["tier"] != "exclude"]
    queries = [" ".join(row["text"].split()) for row in rows]
    codes, documents = list(cards), list(cards.values())
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runtime = Models(device)
    stemmer = snowballstemmer.stemmer("russian")
    failures = {}

    def tokens(value):
        return stemmer.stemWords(re.findall(r"[a-zа-я0-9]+", value.lower().replace("ё", "е")))

    def sparse_ranking(scores):
        return [i for i in np.argsort(-scores, kind="stable")[:60] if scores[i] > 0]

    bm25 = BM25Okapi([tokens(document) for document in documents])
    lexical = [sparse_ranking(bm25.get_scores(tokens(query))) for query in queries]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    char_index = vectorizer.fit_transform(documents)
    char_scores = (vectorizer.transform(queries) @ char_index.T).toarray()
    character = [sparse_ranking(scores) for scores in char_scores]
    runs = {"BM25": [row[:30] for row in lexical],
            "Символьный TF-IDF": [row[:30] for row in character],
            "BM25 + символьный TF-IDF": [rrf(a, b) for a, b in zip(lexical, character)]}
    meta = {"release": release, "index_codes": len(codes), "data_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "tree_sha256": hashlib.sha256(args.tree.read_bytes()).hexdigest(),
            "tiers": dict(Counter(row["tier"] for row in all_rows)), "documents": len(set(row["document_id"] for row in all_rows)),
            "model_revisions": runtime.revisions, "failed_models": failures, "seed": 42, "device": device,
            "torch": torch.__version__, "sentence_transformers": st_version, "rrf_constant": 60,
            "fusion_depth": 60, "rerank_depth": 30}

    def save():
        rankings = {name: [[codes[i] for i in row] for row in values] for name, values in runs.items()}
        export(args.output, rows, rankings, meta)

    save()
    for label, model_id, query_prefix, doc_prefix in ENCODERS:
        print(f"Encoding: {label} ({model_id})", flush=True)
        encoder = None
        try:
            encoder = SentenceTransformer(model_id, revision=runtime.revision(model_id), device=device)
            encoder.max_seq_length = min(512, encoder.max_seq_length)
            encode = {"batch_size": 24, "normalize_embeddings": True, "show_progress_bar": False}
            index = encoder.encode(documents, prompt=doc_prefix, **encode)
            query_vectors = encoder.encode(queries, prompt=query_prefix, **encode)
            scores = query_vectors @ index.T
            if not np.isfinite(scores).all():
                raise ValueError("Invalid cosine scores")
            dense = np.argsort(-scores, axis=1, kind="stable")[:, :60]
            runs[label] = [row[:30] for row in dense]
            runs[f"{label} + BM25"] = [rrf(a, b) for a, b in zip(dense, lexical)]
            if label == "E5-base":
                runs["E5-base + BM25 + символьный TF-IDF"] = [
                    rrf(a, b, c) for a, b, c in zip(dense, lexical, character)]
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            failures[label] = type(error).__name__ + ": " + str(error)
            print(f"Model failed: {label}: {error}", flush=True)
        finally:
            del encoder
            runtime.clear()
        save()

    sources = [name for name in ("BM25", "E5-base", "E5-base + BM25", "BGE-M3 + BM25") if name in runs]
    for label, model_id in RERANKERS:
        reranker = None
        try:
            tokenizer, reranker = runtime.load(model_id, AutoModelForSequenceClassification, fp16=True)
            reranked = runtime.rerank(tokenizer, reranker, queries, documents,
                                      {name: runs[name] for name in sources})
            runs.update({f"{name} → {label}": rankings for name, rankings in reranked.items()})
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            failures[label] = type(error).__name__ + ": " + str(error)
            print(f"Model failed: {label}: {error}", flush=True)
        finally:
            del reranker
            runtime.clear()
        save()
    print(f"Completed {len(runs)} configurations for {len(rows)} queries; failures: {list(failures)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
