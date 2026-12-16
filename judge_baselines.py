"""G-Eval-style rubric scoring and MT-Bench-style blinded pairwise judging.

These are automated LLM-judge baselines, not human validation. One judge call
is made per response for G-Eval and one per unordered answer pair for pairwise.
Malformed judge output is retained as an error with no imputed score.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import binomtest

from api_clients import request_answer

GEVAL_INSTRUCTIONS = """Evaluate the answer for direct relevance to the question, completeness, and clarity. Score the answer as a whole from 1 (very poor) to 5 (excellent). Do not assume factual correctness unless it is evident from the question and answer; this is not external fact-checking. Judge only the answer content, not its source. Return only JSON: {\"score\": integer 1-5, \"rationale\": short string}."""
PAIRWISE_INSTRUCTIONS = """Compare two answers to the same question for relevance, completeness, and clarity. Do not assume factual correctness unless evident from the question and answers; this is not external fact-checking. Ignore style differences unless they affect usefulness. Return only JSON: {\"winner\": \"A\" or \"B\" or \"tie\", \"rationale\": short string}."""


def _append(path: Path, record: dict[str, Any]) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record); f.flush(); os.fsync(f.fileno())


def _json_answer(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Judge did not return a JSON object.")
    return json.loads(text[start:end + 1])


def run_judges(run_dir: str | Path, *, judge_provider: str = "google",
               judge_model: str = "gemini-3.8-flash", run_geval: bool = True,
               run_pairwise: bool = True, retry_failures: bool = False,
               selected_query_ids: list[str] | None = None,
               output_suffix: str = "",
               on_progress=None) -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    responses = pd.read_csv(run_dir / "responses.csv", dtype={"query_id": str})
    dataset = pd.read_csv(run_dir / "dataset.csv", dtype={"query_id": str})
    questions = dataset.set_index("query_id").query_text.astype(str).to_dict()
    successful = responses[responses.status == "success"]
    geval_path = run_dir / f"geval_judgments{output_suffix}.csv"
    pair_path = run_dir / f"pairwise_judgments{output_suffix}.csv"
    old_geval = pd.read_csv(geval_path, dtype={"query_id": str}) if geval_path.exists() and geval_path.stat().st_size else pd.DataFrame()
    old_pair = pd.read_csv(pair_path, dtype={"query_id": str}) if pair_path.exists() and pair_path.stat().st_size else pd.DataFrame()
    done_g = {(str(r.query_id), str(r.provider), str(r.model_id)): str(r.status) for _, r in old_geval.iterrows()} if not old_geval.empty else {}
    done_p = {(str(r.query_id), str(r.left_provider), str(r.right_provider)): str(r.status) for _, r in old_pair.iterrows()} if not old_pair.empty else {}
    answer_groups = {str(k): g.drop_duplicates(["provider", "model_id"], keep="last")
                     for k, g in successful.groupby("query_id", sort=False)}
    if selected_query_ids is not None:
        chosen = {str(qid) for qid in selected_query_ids}
        unknown = chosen - set(answer_groups)
        if unknown:
            raise ValueError(f"Selected judge query IDs have no successful answers: {sorted(unknown)}")
        answer_groups = {qid: group for qid, group in answer_groups.items() if qid in chosen}
    targets = []
    if run_geval:
        targets.extend(("geval", qid, row) for qid, group in answer_groups.items() for _, row in group.iterrows())
    if run_pairwise:
        targets.extend(("pairwise", qid, (group.iloc[i], group.iloc[j]))
                       for qid, group in answer_groups.items() for i in range(len(group)) for j in range(i + 1, len(group)))
    completed = 0
    stop_for_provider_limit = False
    last_request_started = 0.0
    provider_spacing = {"google": 12.0, "groq": 22.0, "perplexity": 1.2}

    def judge_request(prompt: str) -> dict[str, Any]:
        nonlocal last_request_started
        wait = provider_spacing.get(judge_provider, 0.0) - (time.monotonic() - last_request_started)
        if wait > 0:
            time.sleep(wait)
        last_request_started = time.monotonic()
        return request_answer(judge_provider, judge_model, prompt,
                              temperature=0)

    for kind, qid, item in targets:
        if stop_for_provider_limit:
            break
        if kind == "geval":
            answer = item
            key = (qid, str(answer.provider), str(answer.model_id))
            if done_g.get(key) == "success" or (done_g.get(key) == "error" and not retry_failures):
                completed += 1; continue
            prompt = f"{GEVAL_INSTRUCTIONS}\n\nQuestion:\n{questions[qid]}\n\nAnswer:\n{answer.answer}"
            rec = {"experiment_id": manifest["experiment_id"], "query_id": qid,
                   "category": str(dataset.set_index("query_id").loc[qid, "category"]),
                   "provider": answer.provider, "model_id": answer.model_id,
                   "judge_provider": judge_provider, "judge_model": judge_model,
                   "status": "error", "score": "", "rationale": "", "raw_judgment": "",
                   "judge_prompt": prompt, "returned_judge_model": "", "usage_json": "", "response_id": "",
                   "request_id": "", "endpoint": "", "duration_seconds": "",
                   "provider_response_json": "",
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(), "error": ""}
            try:
                judged = judge_request(prompt)
                obj = _json_answer(judged["text"])
                score = int(obj["score"])
                if score < 1 or score > 5:
                    raise ValueError("G-Eval score must be an integer from 1 to 5.")
                rec.update(status="success", score=score, rationale=str(obj.get("rationale", "")), raw_judgment=judged["text"],
                           returned_judge_model=judged.get("returned_model", judge_model),
                           usage_json=json.dumps(judged.get("usage", {})), response_id=judged.get("response_id", ""),
                           request_id=judged.get("request_id", ""), endpoint=judged.get("endpoint", ""),
                           duration_seconds=judged.get("duration_seconds", ""),
                           provider_response_json=json.dumps(judged.get("provider_response_json", {}), ensure_ascii=False))
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                message = str(exc).lower()
                if any(token in message for token in ("429", "quota", "rate_limit", "resource_exhausted",
                                                      "api key not valid", "invalid api key", "insufficient_quota")):
                    stop_for_provider_limit = True
            _append(geval_path, rec); done_g[key] = rec["status"]
        else:
            left, right = item
            lp, rp = str(left.provider), str(right.provider)
            if not lp < rp:
                left, right, lp, rp = right, left, rp, lp
            key = (qid, lp, rp)
            if done_p.get(key) == "success" or (done_p.get(key) == "error" and not retry_failures):
                completed += 1; continue
            swap = int(hashlib.sha256(f"{qid}|{lp}|{rp}".encode()).hexdigest()[:8], 16) % 2 == 1
            answer_a, answer_b = (right, left) if swap else (left, right)
            prompt = f"{PAIRWISE_INSTRUCTIONS}\n\nQuestion:\n{questions[qid]}\n\nAnswer A:\n{answer_a.answer}\n\nAnswer B:\n{answer_b.answer}"
            rec = {"experiment_id": manifest["experiment_id"], "query_id": qid,
                   "category": str(dataset.set_index("query_id").loc[qid, "category"]),
                   "left_provider": lp, "right_provider": rp, "judge_provider": judge_provider,
                   "judge_model": judge_model, "order_swapped": swap, "status": "error",
                   "winner": "", "winner_provider": "", "rationale": "", "raw_judgment": "",
                   "judge_prompt": prompt, "returned_judge_model": "", "usage_json": "", "response_id": "",
                   "request_id": "", "endpoint": "", "duration_seconds": "",
                   "provider_response_json": "",
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(), "error": ""}
            try:
                judged = judge_request(prompt)
                obj = _json_answer(judged["text"])
                winner = str(obj["winner"]).upper()
                if winner not in {"A", "B", "TIE"}:
                    raise ValueError("Pairwise winner must be A, B, or tie.")
                win_provider = "tie" if winner == "TIE" else str(answer_a.provider if winner == "A" else answer_b.provider)
                rec.update(status="success", winner=winner, winner_provider=win_provider,
                           rationale=str(obj.get("rationale", "")), raw_judgment=judged["text"],
                           returned_judge_model=judged.get("returned_model", judge_model),
                           usage_json=json.dumps(judged.get("usage", {})), response_id=judged.get("response_id", ""),
                           request_id=judged.get("request_id", ""), endpoint=judged.get("endpoint", ""),
                           duration_seconds=judged.get("duration_seconds", ""),
                           provider_response_json=json.dumps(judged.get("provider_response_json", {}), ensure_ascii=False))
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                message = str(exc).lower()
                if any(token in message for token in ("429", "quota", "rate_limit", "resource_exhausted",
                                                      "api key not valid", "invalid api key", "insufficient_quota")):
                    stop_for_provider_limit = True
            _append(pair_path, rec); done_p[key] = rec["status"]
        completed += 1
        if on_progress:
            on_progress(completed, len(targets), rec)
    return geval_path, pair_path


def summarize_pairwise(pairwise_csv: str | Path, output_csv: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(pairwise_csv)
    good = frame[frame.status == "success"]
    rows = []
    for (category, left, right), group in good.groupby(["category", "left_provider", "right_provider"]):
        n = len(group); wins_l = int((group.winner_provider == left).sum()); wins_r = int((group.winner_provider == right).sum())
        ties = int((group.winner_provider == "tie").sum())
        non_ties = n - ties
        sign_p = float(binomtest(wins_l, non_ties, 0.5).pvalue) if non_ties else float("nan")
        rows.append({"category": category, "left_provider": left, "right_provider": right, "n": n,
                     "left_wins": wins_l, "right_wins": wins_r, "ties": ties,
                     "left_win_rate_excluding_ties": wins_l / non_ties if non_ties else float("nan"),
                     "two_sided_sign_test_p": sign_p})
    result = pd.DataFrame(rows); result.to_csv(output_csv, index=False)
    return result


def export_geval_scores(geval_csv: str | Path, output_csv: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(geval_csv)
    good = frame[frame.status == "success"]
    scores = pd.DataFrame({"experiment_id": good.experiment_id, "query_id": good.query_id.astype(str),
                           "category": good.category, "provider": good.provider, "model_id": good.model_id,
                           "metric": "g_eval_rubric", "target": "answer_quality_judgment",
                           "score": pd.to_numeric(good.score, errors="coerce")})
    scores.to_csv(output_csv, index=False)
    return scores
