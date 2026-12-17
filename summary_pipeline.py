"""Summaries of the combined answers for each query.

For each query, the successful answers are joined into one labeled block
("[provider | model]\n answer"). Each selected method summarizes that same
block separately: LexRank, Luhn, LSA (sumy), BART, and the Gemini LLM
summarizer (config.LLM_SUMMARIZERS).
"""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config
from api_clients import request_answer
from config import SUMMARY_PROMPT


def _append(path: Path, record: dict[str, Any]) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=config.SUMMARY_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(record)
        f.flush(); os.fsync(f.fileno())


def run_summaries(run_dir: str | Path, methods: list[str] | None = None, *,
                  max_requests: int | None = None,
                  retry_failures: bool = False, selected_query_ids: list[str] | None = None,
                  on_progress=None) -> Path:
    methods = list(methods) if methods is not None else list(config.SUMMARY_METHODS)
    unknown_methods = set(methods) - set(config.SUMMARY_METHODS)
    if unknown_methods:
        raise ValueError(f"Unknown summary methods: {sorted(unknown_methods)}")
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    responses = pd.read_csv(run_dir / "responses.csv", dtype={"query_id": str})
    dataset = pd.read_csv(run_dir / "dataset.csv", dtype={"query_id": str})
    questions = dataset.set_index("query_id").query_text.astype(str).to_dict()
    latest = responses.drop_duplicates(["query_id", "provider", "model_id"], keep="last")
    successful = latest[latest.status == "success"]
    blocks = {}
    block_sources = {}
    response_groups = {str(k): g for k, g in successful.groupby("query_id", sort=False)}
    selected_ids = manifest.get("selected_query_ids", dataset.query_id.astype(str).tolist())
    for query_id in selected_ids:
        group = response_groups.get(query_id, pd.DataFrame())
        labels = []
        sources = []
        for model in manifest["models"]:
            matched = group[(group.provider == model["provider"]) & (group.model_id == model["model_id"])]
            if not matched.empty:
                labels.append(f"[{model['provider']} | {model['model_id']}]\n{matched.iloc[-1].answer}")
                sources.append(f"{model['provider']} | {model['model_id']}")
        blocks[str(query_id)] = "\n\n".join(labels)
        block_sources[str(query_id)] = sources
    path = run_dir / "summaries.csv"
    old = pd.read_csv(path, dtype={"query_id": str}) if path.exists() and path.stat().st_size else pd.DataFrame()
    done = {(str(r.query_id), str(r.method)): str(r.status) for _, r in old.iterrows()} if not old.empty else {}
    # Initialize BART once and preserve which checkpoint was actually loaded.
    bart = None
    bart_load_error = ""
    if "bart" in methods:
        try:
            from summarizers.abstractive import AbstractiveSummarizer
            bart = AbstractiveSummarizer(config.BART_MODEL)
        except Exception as exc:
            bart_load_error = f"{type(exc).__name__}: {exc}"
    query_ids = list(blocks)
    if selected_query_ids is not None:
        requested = {str(qid) for qid in selected_query_ids}
        unknown = requested - set(query_ids)
        if unknown:
            raise ValueError(f"Selected summary query IDs are absent from the run: {sorted(unknown)}")
        query_ids = [qid for qid in query_ids if qid in requested]
    total = len(query_ids) * len(methods); completed = 0
    api_calls = 0
    # LLM summary calls are spaced per provider; a quota or key error stops
    # further calls for that summarizer only.
    stopped_llm: set[str] = set()
    last_llm_start: dict[str, float] = {}
    for query_id in query_ids:
        source = blocks[query_id]
        for method in methods:
            if method in stopped_llm:
                continue
            key = (query_id, method)
            if done.get(key) == "success" or (done.get(key) == "error" and not retry_failures):
                completed += 1
                continue
            rec = {"experiment_id": manifest["experiment_id"], "query_id": query_id,
                   "category": str(dataset.set_index("query_id").loc[query_id, "category"]),
                   "method": method, "model_id": (config.LLM_SUMMARIZERS[method][1] if method in config.LLM_SUMMARIZERS else
                                                   (bart.model_name if method == "bart" and bart else "")),
                   "status": "error", "source_models": json.dumps(block_sources[query_id]),
                   "input_text": source, "summary_text": "", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "request_prompt": "",
                   "temperature": config.SUMMARY_TEMPERATURE if method in config.LLM_SUMMARIZERS else "",
                   "max_output_tokens": config.SUMMARY_MAX_OUTPUT_TOKENS if method in config.LLM_SUMMARIZERS else "",
                   "duration_seconds": "", "usage_json": "", "response_id": "", "provider_response_json": "", "error": "",
                   "date": datetime.now(timezone.utc).date().isoformat()}
            try:
                if not source.strip():
                    raise ValueError("No successful model answers for this query; summary not produced.")
                started = datetime.now(timezone.utc)
                if method in {"lexrank", "luhn", "lsa"}:
                    from summarizers import extractive
                    summarizer = getattr(extractive, f"summarize_{method}")
                    output = summarizer(source, sentences_count=config.EXTRACTIVE_SENTENCES)
                    if output.startswith("[Error"):
                        raise RuntimeError(output)
                elif method == "bart":
                    if bart is None:
                        raise RuntimeError(bart_load_error or "BART model did not load.")
                    output = bart.summarize(source, max_length=config.BART_MAX_SUMMARY_LENGTH,
                                            min_length=config.BART_MIN_SUMMARY_LENGTH)
                    if output.startswith("[Error") or output.startswith("[Summarization Error"):
                        raise RuntimeError(output)
                    rec["model_id"] = bart.model_name
                elif method in config.LLM_SUMMARIZERS:
                    provider, model_id = config.LLM_SUMMARIZERS[method]
                    prompt = SUMMARY_PROMPT.format(query=questions[query_id], answers=source)
                    rec["request_prompt"] = prompt
                    spacing = config.PROVIDER_SPACING_SECONDS.get(provider, 0.0)
                    wait = spacing - (time.monotonic() - last_llm_start.get(provider, float("-inf")))
                    if wait > 0:
                        time.sleep(wait)
                    last_llm_start[provider] = time.monotonic()
                    api_calls += 1
                    if max_requests is not None and api_calls > max_requests:
                        raise RuntimeError("Summary API request cap reached.")
                    result = request_answer(provider, model_id, prompt,
                                            temperature=config.SUMMARY_TEMPERATURE,
                                            max_output_tokens=config.SUMMARY_MAX_OUTPUT_TOKENS)
                    output = result["text"]
                    rec.update(model_id=result["returned_model"], usage_json=json.dumps(result.get("usage", {})),
                               response_id=result.get("response_id", ""), duration_seconds=result.get("duration_seconds", ""),
                               provider_response_json=json.dumps(result.get("provider_response_json", {}), ensure_ascii=False))
                else:
                    raise ValueError(f"Unknown summary method: {method}")
                rec.update(status="success", summary_text=output)
                if not rec["duration_seconds"]:
                    rec["duration_seconds"] = (datetime.now(timezone.utc) - started).total_seconds()
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                message = str(exc).lower()
                if method in config.LLM_SUMMARIZERS and ("429" in message or "resource_exhausted" in message
                                                    or "quota" in message or "http 401" in message
                                                    or "http 403" in message or "api key not valid" in message):
                    stopped_llm.add(method)
            _append(path, rec)
            completed += 1
            if on_progress:
                on_progress(completed, total, rec)
    return path
