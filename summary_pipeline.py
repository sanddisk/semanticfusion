"""One-at-a-time summary ablations over the same labeled concatenated answers."""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from api_clients import request_answer

SUMMARY_PROMPT = """You are summarizing several answers to one question. Produce a concise synthesis that preserves key information, states disagreements or uncertainty, and does not add unsupported facts. Do not choose a winner or claim correctness unless the source answers establish it.

Question:
{query}

Labeled model answers:
{answers}

Write the synthesis only."""


def _append(path: Path, record: dict[str, Any]) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)
        f.flush(); os.fsync(f.fileno())


def run_summaries(run_dir: str | Path, methods: list[str], *, gemini_model: str = "gemini-3.8-flash",
                  max_requests: int | None = None,
                  retry_failures: bool = False, selected_query_ids: list[str] | None = None,
                  on_progress=None) -> Path:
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
            bart = AbstractiveSummarizer(local_files_only=True)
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
    stop_gemini = False
    last_gemini_start = 0.0
    # Space Gemini summary calls to stay under common request-rate limits; the
    # API's own rate-limit response still stops the run.
    gemini_spacing_seconds = 4.0
    for query_id in query_ids:
        if stop_gemini:
            break
        source = blocks[query_id]
        for method in methods:
            if stop_gemini:
                break
            key = (query_id, method)
            if done.get(key) == "success" or (done.get(key) == "error" and not retry_failures):
                completed += 1
                continue
            rec = {"experiment_id": manifest["experiment_id"], "query_id": query_id,
                   "category": str(dataset.set_index("query_id").loc[query_id, "category"]),
                   "method": method, "model_id": (gemini_model if method == "gemini_summary" else
                                                   (bart.model_name if method == "bart" and bart else "")),
                   "status": "error", "source_models": json.dumps(block_sources[query_id]),
                   "input_text": source, "summary_text": "", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "request_prompt": "", "temperature": 0.2, "max_output_tokens": "none",
                   "duration_seconds": "", "usage_json": "", "response_id": "", "provider_response_json": "", "error": ""}
            try:
                if not source.strip():
                    raise ValueError("No successful model answers for this query; summary not produced.")
                started = datetime.now(timezone.utc)
                if method in {"lexrank", "luhn", "lsa"}:
                    from summarizers import extractive
                    summarizer = getattr(extractive, f"summarize_{method}")
                    output = summarizer(source, sentences_count=2)
                    if output.startswith("[Error"):
                        raise RuntimeError(output)
                elif method == "bart":
                    if bart is None:
                        raise RuntimeError(bart_load_error or "BART model did not load.")
                    output = bart.summarize(source)
                    if output.startswith("[Error") or output.startswith("[Summarization Error"):
                        raise RuntimeError(output)
                    rec["model_id"] = bart.model_name
                elif method == "gemini_summary":
                    prompt = SUMMARY_PROMPT.format(query=questions[query_id], answers=source)
                    rec["request_prompt"] = prompt
                    wait = gemini_spacing_seconds - (time.monotonic() - last_gemini_start)
                    if wait > 0:
                        time.sleep(wait)
                    last_gemini_start = time.monotonic()
                    api_calls += 1
                    if max_requests is not None and api_calls > max_requests:
                        raise RuntimeError("Summary API request cap reached.")
                    result = request_answer("google", gemini_model, prompt, temperature=0.2)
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
                if method == "gemini_summary" and ("429" in message or "resource_exhausted" in message
                                                    or "quota" in message or "http 401" in message
                                                    or "http 403" in message or "api key not valid" in message):
                    stop_gemini = True
            _append(path, rec)
            completed += 1
            if on_progress:
                on_progress(completed, total, rec)
    return path
