"""Similarity scoring of answers and summaries (no API calls).

Metrics (config.METRICS):
  tfidf_cosine             scikit-learn TF-IDF cosine (config.TFIDF_PARAMS)
  gensim_tfidf_bow_cosine  plain cosine over Gensim TF-IDF bag-of-words vectors
  sbert_cosine             Sentence-BERT cosine (config.SBERT_MODEL)

Targets: query_to_answer, query_to_summary, summary_to_source_block,
answer_to_answer. TF-IDF and Gensim models are fitted over all texts of one
target. ROUGE/BLEU/BERTScore are computed only when the dataset has a
non-empty gold_reference column.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config

METRICS = ("tfidf_cosine", "gensim_tfidf_bow_cosine", "sbert_cosine",
           "rouge1_f", "rouge2_f", "rougeL_f", "bleu", "bertscore_f1")


def _score_pairs(pairs: list[tuple[str, str]], meta: list[dict], selected: set[str]) -> dict[str, list[float]]:
    output: dict[str, list[float]] = {}
    texts = [text for pair in pairs for text in pair]
    groups: dict[str, list[int]] = {}
    for index, info in enumerate(meta):
        groups.setdefault(info["target"], []).append(index)
    if "tfidf_cosine" in selected:
        scores = [float("nan")] * len(pairs)
        for indices in groups.values():
            block = [text for i in indices for text in pairs[i]]
            try:
                vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
                matrix = vectorizer.fit_transform(block)
                for local_i, output_i in enumerate(indices):
                    scores[output_i] = float(cosine_similarity(matrix[2*local_i], matrix[2*local_i+1])[0, 0])
            except ValueError:
                continue
        output["tfidf_cosine"] = scores
    if "gensim_tfidf_bow_cosine" in selected:
        from gensim import corpora, matutils, models
        scores = [float("nan")] * len(pairs)
        for indices in groups.values():
            # Fit IDF across the complete operand corpus for this comparison
            # target. Fitting a two-document TF-IDF model separately for each
            # pair can zero every shared term under Gensim's unsmoothed IDF.
            block = [text for i in indices for text in pairs[i]]
            tokenized = []
            for text in block:
                tokens = re.sub(r"[^a-zA-Z\s]", "", text.lower()).split()
                tokenized.append(tokens if tokens else ["empty"])
            dictionary = corpora.Dictionary(tokenized)
            bow = [dictionary.doc2bow(tokens) for tokens in tokenized]
            tfidf = list(models.TfidfModel(bow)[bow])
            for local_i, output_i in enumerate(indices):
                if tfidf[2*local_i] and tfidf[2*local_i+1]:
                    scores[output_i] = float(matutils.cossim(tfidf[2*local_i], tfidf[2*local_i+1]))
        output["gensim_tfidf_bow_cosine"] = scores
    if "sbert_cosine" in selected:
        # This study uses the PyTorch SentenceTransformer backend. Avoid an
        # optional TensorFlow/Keras 3 installation blocking PyTorch inference.
        os.environ["USE_TF"] = "0"
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.SBERT_MODEL, device=config.SBERT_DEVICE)
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        output["sbert_cosine"] = [float(np.dot(embeddings[2*i], embeddings[2*i+1])) for i in range(len(pairs))]
    return output


def score_file(responses_csv: str, output_csv: str, *, include_sbert: bool = True,
               include_tfidf: bool = True, include_gensim: bool = True,
               summaries_csv: str | None = None,
               reference_metrics: list[str] | None = None) -> pd.DataFrame:
    responses = pd.read_csv(responses_csv, dtype={"query_id": str})
    run_dir = Path(responses_csv).parent
    dataset_path = run_dir / "dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError("Run folder does not contain its frozen dataset.csv.")
    from experiment_pipeline import sha256_file
    import json
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if sha256_file(dataset_path) != manifest["dataset_sha256"]:
        raise ValueError("Dataset hash does not match the run manifest.")
    dataset = pd.read_csv(dataset_path, dtype={"query_id": str})
    query_map = dataset.set_index("query_id").query_text.astype(str).to_dict()
    categories = dataset.set_index("query_id").category.astype(str).to_dict()
    references = (dataset.set_index("query_id").gold_reference.fillna("").astype(str).to_dict()
                  if "gold_reference" in dataset.columns else {})
    records: list[dict] = []
    pairs: list[tuple[str, str]] = []
    meta: list[dict] = []
    successes = responses[responses.status == "success"]
    reference_records: list[dict] = []
    for _, row in successes.iterrows():
        qid = str(row.query_id)
        if qid not in query_map:
            continue
        pairs.append((query_map[qid], str(row.answer)))
        meta.append({"experiment_id": row.experiment_id, "query_id": qid, "category": categories[qid],
                     "provider": row.provider, "model_id": row.model_id, "target": "query_to_answer"})
        reference = references.get(qid, "").strip()
        if reference:
            reference_records.append({"experiment_id": row.experiment_id, "query_id": qid,
                                      "category": categories[qid], "provider": row.provider,
                                      "model_id": row.model_id, "target": "answer_to_gold_reference",
                                      "reference": reference, "candidate": str(row.answer)})

    summaries_path = Path(summaries_csv) if summaries_csv else run_dir / "summaries.csv"
    summary_rows = []
    if summaries_path.exists():
        summaries = pd.read_csv(summaries_path, dtype={"query_id": str})
        summary_rows = [r for _, r in summaries[summaries.status == "success"].iterrows()]
        for row in summary_rows:
            qid = str(row.query_id)
            if qid not in query_map:
                continue
            pairs.append((query_map[qid], str(row.summary_text)))
            meta.append({"experiment_id": row.experiment_id, "query_id": qid, "category": row.category,
                         "provider": "summary", "model_id": row.method, "target": "query_to_summary"})
            pairs.append((str(row.input_text), str(row.summary_text)))
            meta.append({"experiment_id": row.experiment_id, "query_id": qid, "category": row.category,
                         "provider": "summary", "model_id": row.method, "target": "summary_to_source_block"})

    # Preserve the original answer-to-answer comparison as a separate target.
    for qid, group in successes.groupby("query_id", sort=False):
        # Fixed provider order, so each pair is always labelled the same way.
        group = group.drop_duplicates(["provider", "model_id"], keep="last").sort_values("provider")
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = group.iloc[i], group.iloc[j]
                qid = str(qid)
                pairs.append((str(left.answer), str(right.answer)))
                meta.append({"experiment_id": left.experiment_id, "query_id": qid, "category": categories.get(qid, ""),
                             "provider": "answer_pair", "model_id": f"{left.provider}__{right.provider}",
                             "target": "answer_to_answer"})

    if not pairs:
        raise ValueError("No successful response or summary pairs are available to score.")
    selected = set()
    if include_tfidf: selected.add("tfidf_cosine")
    if include_gensim: selected.add("gensim_tfidf_bow_cosine")
    if include_sbert: selected.add("sbert_cosine")
    if not selected:
        raise ValueError("Select at least one metric.")
    metric_values = _score_pairs(pairs, meta, selected)
    rows = []
    for metric, values in metric_values.items():
        for info, score in zip(meta, values):
            rows.append({**info, "metric": metric, "score": score})
    requested = set(reference_metrics or [])
    allowed = {"rouge", "bleu", "bertscore"}
    if requested - allowed:
        raise ValueError(f"Unknown reference metrics: {sorted(requested - allowed)}")
    if requested and not reference_records:
        raise ValueError("Reference metrics need non-empty, author-reviewed gold_reference values in the dataset CSV.")
    if reference_records and requested:
        refs = [item["reference"] for item in reference_records]
        candidates = [item["candidate"] for item in reference_records]
        ref_scores: dict[str, list[float]] = {}
        if "rouge" in requested:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
            scored = [scorer.score(ref, cand) for ref, cand in zip(refs, candidates)]
            for metric, key in (("rouge1_f", "rouge1"), ("rouge2_f", "rouge2"), ("rougeL_f", "rougeL")):
                ref_scores[metric] = [float(item[key].fmeasure) for item in scored]
        if "bleu" in requested:
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
            smoothing = SmoothingFunction().method1
            ref_scores["bleu"] = [float(sentence_bleu([ref.split()], cand.split(), smoothing_function=smoothing))
                                  for ref, cand in zip(refs, candidates)]
        if "bertscore" in requested:
            from bert_score import score as bert_score
            _, _, f1 = bert_score(candidates, refs, lang="en", verbose=False)
            ref_scores["bertscore_f1"] = [float(value) for value in f1.tolist()]
        for metric, values in ref_scores.items():
            for item, score in zip(reference_records, values):
                rows.append({key: item[key] for key in
                             ("experiment_id", "query_id", "category", "provider", "model_id", "target")}
                            | {"metric": metric, "score": score})
    output = pd.DataFrame(rows)
    output.to_csv(output_csv, index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a run folder's responses and summaries.")
    parser.add_argument("responses_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--summaries-csv")
    parser.add_argument("--no-sbert", action="store_true")
    args = parser.parse_args()
    score_file(args.responses_csv, args.output_csv, include_sbert=not args.no_sbert,
               summaries_csv=args.summaries_csv)
