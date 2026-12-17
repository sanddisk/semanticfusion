"""Batch runner: every query x every configured model, with append-only, resumable records.

Providers run in parallel threads; requests to the same provider are spaced by
config.PROVIDER_SPACING_SECONDS.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
from queue import Queue
import threading
import time
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config
from api_clients import SYSTEM_PROMPT, request_answer

REQUIRED_COLUMNS = {"query_id", "category", "query_text"}
PROMPT_VERSION = config.PROMPT_VERSION


def _package_versions() -> dict[str, str]:
    versions = {}
    for distribution in ("pandas", "numpy", "scipy", "scikit-learn", "gensim", "sentence-transformers",
                         "torch", "transformers", "sumy", "requests"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"query_id": str, "category": str, "query_text": str})
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
    if df[list(REQUIRED_COLUMNS)].isna().any().any() or (df.query_text.str.strip() == "").any():
        raise ValueError("query_id, category, and query_text must be populated.")
    if df.query_id.duplicated().any():
        raise ValueError("query_id values must be unique.")
    return df


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=config.RESPONSE_COLUMNS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(record)
        stream.flush()
        os.fsync(stream.fileno())


def run_experiment(dataset_path: str | Path, output_root: str | Path, experiment_id: str,
                   models: list[dict[str, str]] | None = None, *, temperature: float = config.TEMPERATURE,
                   max_output_tokens: int | None = config.MAX_OUTPUT_TOKENS,
                   perplexity_web_search: bool = config.PERPLEXITY_WEB_SEARCH,
                   retry_failures: bool = False, selected_query_ids: list[str] | None = None,
                   retry_providers: set[str] | None = None,
                   selected_providers: set[str] | None = None,
                   max_requests: int | None = None,
                   on_progress=None) -> Path:
    """Run configured provider/model pairs; no implicit retry or key logging."""
    models = models if models is not None else config.MODELS
    df = load_dataset(dataset_path)
    dataset_hash = sha256_file(dataset_path)
    if selected_query_ids is not None:
        unknown = set(selected_query_ids) - set(df.query_id.astype(str))
        if unknown:
            raise ValueError(f"Selected query IDs are absent from the dataset: {sorted(unknown)}")
        df = df[df.query_id.isin(selected_query_ids)].copy()
    run_config = {"experiment_id": experiment_id, "dataset_sha256": dataset_hash, "models": models,
              "temperature": temperature, "max_output_tokens": max_output_tokens,
              "perplexity_web_search": perplexity_web_search, "prompt_version": PROMPT_VERSION,
              "system_prompt": SYSTEM_PROMPT, "selected_query_ids": list(df.query_id.astype(str))}
    config_hash = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()
    run_dir = Path(output_root) / experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    saved_dataset = run_dir / "dataset.csv"
    if saved_dataset.exists() and sha256_file(saved_dataset) != dataset_hash:
        raise ValueError("The stored run dataset differs from the selected CSV; create a new experiment_id.")
    if not saved_dataset.exists():
        shutil.copyfile(dataset_path, saved_dataset)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("config_sha256") != config_hash:
            raise ValueError("This experiment_id already exists with a different dataset/configuration. Choose a new ID.")
    else:
        manifest = {**run_config, "config_sha256": config_hash, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                    "package_versions": _package_versions(),
                    "status": "in_progress"}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Calls from each provider are paced across workers; providers may progress
    # concurrently. Keep this execution detail in the manifest
    # without changing the study-parameter hash, so an interrupted run resumes.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schedule = manifest.setdefault("request_schedule_history", [])
    schedule.append({"started_utc": datetime.now(timezone.utc).isoformat(),
                     "policy": "provider-specific minimum start spacing; providers run concurrently",
                     "minimum_start_spacing_seconds": dict(config.PROVIDER_SPACING_SECONDS),
                     "selected_providers": sorted(selected_providers) if selected_providers else None})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records_path = run_dir / "responses.csv"
    existing = pd.read_csv(records_path) if records_path.exists() and records_path.stat().st_size else pd.DataFrame()
    done: dict[tuple[str, str, str], str] = {}
    if not existing.empty:
        for _, row in existing.iterrows():
            done[(str(row.query_id), str(row.provider), str(row.model_id))] = str(row.status)
    total = len(df) * len(models)
    rows = df.to_dict(orient="records")
    pending_by_model: list[tuple[dict[str, str], list[dict[str, Any]]]] = []
    pending_total = 0
    provider_spacing = dict(config.PROVIDER_SPACING_SECONDS)
    pace_lock = threading.Lock()
    last_request_started: dict[str, float] = {}
    for model in models:
        provider, model_id = model["provider"], model["model_id"]
        if selected_providers is not None and provider not in selected_providers:
            continue
        pending = [row for row in rows
                   if not (done.get((str(row["query_id"]), provider, model_id)) == "success"
                           or (done.get((str(row["query_id"]), provider, model_id)) == "error"
                               and (not retry_failures or (retry_providers is not None and provider not in retry_providers))))]
        pending_by_model.append((model, pending))
        pending_total += len(pending)
    completed = total - pending_total
    results_queue: Queue[dict[str, Any] | None] = Queue()
    provider_stop: dict[str, threading.Event] = {}
    for model, _ in pending_by_model:
        provider_stop.setdefault(model["provider"], threading.Event())

    def run_provider(model: dict[str, str], provider_rows: list[dict[str, Any]]) -> None:
        provider, model_id = model["provider"], model["model_id"]
        try:
            for row in provider_rows:
                if provider_stop[provider].is_set():
                    break
                record = {"experiment_id": experiment_id, "query_id": str(row["query_id"]), "category": str(row["category"]),
                      "provider": provider, "model_id": model_id, "prompt_version": PROMPT_VERSION,
                      "temperature": temperature,
                      "max_output_tokens": max_output_tokens if max_output_tokens is not None else "none",
                      "perplexity_web_search": perplexity_web_search if provider == "perplexity" else "",
                      "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "error",
                      "answer": "", "returned_model": "", "usage_json": "", "response_id": "",
                      "request_id": "", "endpoint": "", "duration_seconds": "", "provider_response_json": "", "error": ""}
                try:
                    # Enforce spacing globally per provider, including if multiple
                    # model workers for one provider are active concurrently.
                    with pace_lock:
                        now = time.monotonic()
                        wait = provider_spacing.get(provider, 0.0) - (now - last_request_started.get(provider, float("-inf")))
                        if wait > 0:
                            time.sleep(wait)
                        last_request_started[provider] = time.monotonic()
                    # Timestamp = when this request is actually sent.
                    record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
                    result = request_answer(provider, model_id, str(row["query_text"]), temperature=temperature,
                                            max_output_tokens=max_output_tokens,
                                            perplexity_web_search=perplexity_web_search)
                    record.update(status="success", answer=result["text"], returned_model=result["returned_model"],
                                  usage_json=json.dumps(result.get("usage", {}), ensure_ascii=False),
                                  response_id=result.get("response_id", ""), request_id=result.get("request_id", ""),
                                  endpoint=result.get("endpoint", ""), duration_seconds=result.get("duration_seconds", ""),
                                  provider_response_json=json.dumps(result.get("provider_response_json", {}), ensure_ascii=False))
                except Exception as exc:  # record provider/network failures, then continue
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    message = str(exc).lower()
                    if provider == "google" and ("generate_content_free_tier_requests" in message
                                                  or ("429" in message and "quota exceeded" in message)
                                                  or "api key not valid" in message
                                                  or "api_key_invalid" in message
                                                  or "invalid api key" in message
                                                  or ("403" in message and "free tier is not available for this project" in message)):
                        provider_stop[provider].set()
                results_queue.put(record)
        finally:
            results_queue.put(None)

    active_models = [(model, pending) for model, pending in pending_by_model if pending]
    if max_requests is not None:
        if max_requests < 1:
            raise ValueError("max_requests must be positive when provided.")
        remaining = max_requests
        capped_models = []
        for model, pending in active_models:
            chosen = pending[:remaining]
            if chosen:
                capped_models.append((model, chosen))
                remaining -= len(chosen)
            if remaining == 0:
                break
        active_models = capped_models
        pending_total = sum(len(pending) for _, pending in active_models)
        completed = total - pending_total
    if active_models:
        with ThreadPoolExecutor(max_workers=len(active_models)) as executor:
            futures = [executor.submit(run_provider, model, pending) for model, pending in active_models]
            finished_workers = 0
            while finished_workers < len(futures):
                record = results_queue.get()
                if record is None:
                    finished_workers += 1
                    continue
                _append(records_path, record)
                done[(record["query_id"], record["provider"], record["model_id"])] = record["status"]
                completed += 1
                if on_progress:
                    on_progress(completed, total, record)
            for future in futures:
                future.result()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    final_records = pd.read_csv(records_path) if records_path.exists() else pd.DataFrame()
    latest_status: dict[tuple[str, str, str], str] = {}
    if not final_records.empty:
        for _, record in final_records.iterrows():
            latest_status[(str(record.query_id), str(record.provider), str(record.model_id))] = str(record.status)
    expected = {(str(row["query_id"]), model["provider"], model["model_id"])
                for row in rows for model in models}
    is_complete = all(latest_status.get(key) == "success" for key in expected)
    manifest.update(status="complete" if is_complete else "partial",
                    last_batch_completed_utc=datetime.now(timezone.utc).isoformat(),
                    attempted_records=int(final_records.shape[0]))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir
