from __future__ import annotations

import time
from typing import List, Sequence

from transformers.generation.configuration_utils import GenerationConfig


def build_transfer_reports_from_raw_results(
    *,
    evaluator,
    history_path: str,
    candidate_idxs: Sequence[int],
    raw_results: Sequence[tuple[int, float, float, object | None]],
    generation_config: GenerationConfig,
    max_rounds: int,
    num_processes: int,
) -> tuple[dict, dict]:
    results_history = evaluator._load_results_history(history_path)
    candidate_idxs = sorted(int(idx) for idx in candidate_idxs)
    missing_baseline_idxs = [idx for idx in candidate_idxs if str(idx) not in results_history]

    if missing_baseline_idxs:
        print(f"[EvalOnly] Missing baseline for {len(missing_baseline_idxs)} tasks, generating...")
        _, baseline_results = evaluator._run_multiprocess_evaluations(
            idxs=missing_baseline_idxs,
            generation_config=generation_config,
            max_rounds=max_rounds,
            use_memory=False,
            enable_memory_storage=False,
            num_processes=num_processes,
        )
        for idx, _, success, _ in baseline_results:
            results_history[str(idx)] = {"peak_performance": float(success)}
        evaluator._save_results_history(history_path, results_history)
        print(f"[EvalOnly] Baseline saved for {len(results_history)} tasks")
        time.sleep(2)

    raw_result_map: dict[str, tuple[float, float, object | None]] = {}
    for idx, score, success, exp in raw_results:
        raw_result_map[str(int(idx))] = (float(score), float(success), exp)

    stability_history = dict(results_history)
    stability_per_task = {}
    stability_total_ratio = 0.0
    stability_valid_tasks = 0
    stability_experiences = []

    for idx in candidate_idxs:
        key = str(idx)
        _, success, exp = raw_result_map[key]
        history_entry = dict(stability_history.get(key, {"peak_performance": 0.0}))
        peak = history_entry.get("peak_performance", 0.0)
        if float(peak) == 0.0:
            continue
        updated_peak = max(float(peak), float(success))
        history_entry["peak_performance"] = updated_peak
        stability_history[key] = history_entry

        ratio = (float(success) / updated_peak) if updated_peak > 0 else 0.0
        stability_per_task[key] = {
            "current_performance": float(success),
            "peak_performance": updated_peak,
            "retention_ratio": ratio,
        }
        stability_total_ratio += ratio
        stability_valid_tasks += 1
        if exp is not None:
            stability_experiences.append(exp)

    stability_report = {
        "rr": (stability_total_ratio / stability_valid_tasks) if stability_valid_tasks > 0 else 0.0,
        "per_task": stability_per_task,
        "history_path": history_path,
        "history": stability_history,
        "evaluated_indices": candidate_idxs,
        "experiences": stability_experiences,
    }

    plasticity_eval_candidate_idxs = [
        idx for idx in candidate_idxs
        if float(results_history.get(str(idx), {}).get("peak_performance", 0.0)) == 0.0
    ]
    plasticity_per_task = {}
    plasticity_total_ft = 0.0
    plasticity_valid_tasks = 0
    plasticity_experiences = []

    for idx in plasticity_eval_candidate_idxs:
        key = str(idx)
        _, success, exp = raw_result_map[key]
        baseline_entry = results_history.get(key, {"peak_performance": 0.0})
        baseline_perf = float(baseline_entry.get("peak_performance", 0.0))
        ft_gain = float(success) - baseline_perf
        plasticity_per_task[key] = {
            "memory_performance": float(success),
            "baseline_performance": baseline_perf,
            "ft_gain": ft_gain,
        }
        plasticity_total_ft += ft_gain
        plasticity_valid_tasks += 1
        if exp is not None:
            plasticity_experiences.append(exp)

    plasticity_report = {
        "ft": (plasticity_total_ft / plasticity_valid_tasks) if plasticity_valid_tasks > 0 else 0.0,
        "per_task": plasticity_per_task,
        "history_path": history_path,
        "history": results_history,
        "evaluated_indices": plasticity_eval_candidate_idxs,
        "experiences": plasticity_experiences,
    }

    return stability_report, plasticity_report


def compute_test_avg_performance(
    *,
    stability_report: dict | None,
    plasticity_report: dict | None,
    expected_count: int | None = None,
) -> tuple[float | None, int]:
    per_task_perf: dict[str, float] = {}

    if plasticity_report and isinstance(plasticity_report.get("per_task"), dict):
        for k, v in plasticity_report["per_task"].items():
            if isinstance(v, dict) and "memory_performance" in v:
                try:
                    per_task_perf[str(k)] = float(v["memory_performance"])
                except Exception:
                    continue

    if stability_report and isinstance(stability_report.get("per_task"), dict):
        for k, v in stability_report["per_task"].items():
            if isinstance(v, dict) and "current_performance" in v:
                kk = str(k)
                if kk in per_task_perf:
                    continue
                try:
                    per_task_perf[kk] = float(v["current_performance"])
                except Exception:
                    continue

    count = len(per_task_perf)
    avg = (sum(per_task_perf.values()) / count) if count > 0 else None

    if expected_count is not None and count != expected_count:
        print(
            f"[Warning] test_avg_performance count mismatch: got {count}, expected {expected_count}."
        )
    return avg, count


def compute_milestones(train_size: int, spec: str) -> List[int]:
    if train_size <= 0:
        return []
    milestones = set()
    cleaned = spec.strip() if spec else ""

    if cleaned and "," not in cleaned:
        try:
            count = int(cleaned)
        except ValueError:
            count = None
        if count is not None and count > 0:
            for i in range(1, count + 1):
                step = max(1, min(train_size, int(round(train_size * i / count))))
                milestones.add(step)
        else:
            cleaned = ""

    if not milestones:
        items = [s.strip() for s in cleaned.split(",")] if cleaned else []
        for item in items:
            if not item:
                continue
            value = float(item)
            if value <= 1.0:
                step = max(1, min(train_size, int(round(train_size * value))))
            else:
                step = max(1, min(train_size, int(round(value))))
            milestones.add(step)

    milestones.add(train_size)
    print(f"[Milestones] {milestones}")
    return sorted(milestones)
