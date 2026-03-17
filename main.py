#!/usr/bin/env python3
"""
main.py — Online learning + evaluation for memory-augmented LLM agents.

Core workflow:
1. Traverse training tasks sequentially, interact, and store experience into Memory.
2. At configurable milestones, run stability/plasticity evaluation on a held-out test set.
3. Results and logs are written to the specified output directory.

Modes:
  - Online learning (default): train on --train_index_file, evaluate at milestones on --eval_index_file.
  - Baseline evaluation (--run_baseline_eval): no-memory evaluation on --eval_index_file only.
  - Eval-only (--run_eval_only): evaluate with memory on --eval_index_file only (no training).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Optional
import time
from tqdm import tqdm
import uuid
from transformers.generation.configuration_utils import GenerationConfig
import matplotlib.pyplot as plt
import requests

plt.switch_backend("Agg")

REPO_ROOT = Path(__file__).resolve().parent
AGENT_GYM_ROOT = REPO_ROOT / "AgentGym"
if str(AGENT_GYM_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_GYM_ROOT))

from agentenv.controller import MEMORY_CLS_MAP  # noqa: E402
from agentenv.controller import APIAgent, Evaluator  # noqa: E402
from agentenv.controller.memory import NullMemory  # noqa: E402
from agentenv.controller.reme_memory import (  # noqa: E402
    RawMemory,
    HybridTrajInsightMemory,
    StrategyMemory,
    StrategyRewriteMemory,
    StrategyInsightStepMemory,
    init_workspace_from_checkpoint,
    load_workspace_from_file,
    get_workspace_memory_count,
)
from agentenv.envs import (  # noqa: E402
    AlfWorldTask,
    BabyAITask,
    SciworldTask,
    WebshopTask,
)


TASK_REGISTRY = {
    "alfworld": AlfWorldTask,
    "babyai": BabyAITask,
    "sciworld": SciworldTask,
    "webshop": WebshopTask,
}

ENV_TRAIN_TEST_IDX = {
    "alfworld": {"train": (0, 2420), "test": (2420, 2620)},
    "babyai": {"train": (0, 810), "test": (811, 900)},
    "sciworld": {"train": (0, 2120), "test": (2120, 2320)},
    "webshop": {"train": (0, 3930), "test": (3930, 4130)},
}

ENV_MAX_TURNS = {
    "alfworld": 50,
    "sciworld": 50,
    "webshop": 30,
    "babyai": 20,
}

ENV_PORT = {
    "alfworld": 36002,
    "sciworld": 36004,
    "webshop": 36005,
    "babyai": 36006,
}


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------

def load_indices_file(indices_file: str) -> List[int]:
    with open(indices_file, "r") as f:
        data = json.load(f)
        indices = [int(item["item_id"].split("_")[-1]) for item in data]
    return indices


def _dedupe_preserve_order(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for v in values:
        v = int(v)
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def normalize_indices_to_abs(
    indices: Sequence[int],
    *,
    train_start: int,
    train_end: int,
) -> list[int]:
    """Normalize indices to absolute indices for the env server."""
    idxs = _dedupe_preserve_order([int(x) for x in indices])
    train_len = max(0, int(train_end) - int(train_start))
    if train_start > 0 and idxs and min(idxs) >= 0 and max(idxs) < train_len:
        return [x + train_start for x in idxs]
    return idxs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Online learning + evaluation for memory-augmented LLM agents"
    )

    # Environment & data
    parser.add_argument("--env_name", type=str, choices=TASK_REGISTRY.keys(), default="alfworld")
    parser.add_argument("--env_server_base", type=str, required=True,
                        help="Environment server base url, e.g. http://127.0.0.1:36002")
    parser.add_argument("--train_env_server_base", type=str, default=None)
    parser.add_argument("--eval_env_server_base", type=str, default=None)
    parser.add_argument("--train_size", type=int, default=200)
    parser.add_argument("--timeout", type=int, default=300)

    # Agent / model config
    parser.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base_url", type=str,
                        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_rounds", type=int, default=None)
    parser.add_argument("--eval_max_rounds", type=int, default=None)
    parser.add_argument("--eval_processes", type=int, default=2)

    # Index files (required for online/prewarm/eval modes)
    parser.add_argument("--train_index_file", type=str, default="",
                        help='JSON index file for training set, format: [{"item_id":"alfworld_1682"}, ...]')
    parser.add_argument("--eval_index_file", type=str, default="",
                        help='JSON index file for eval/test set')
    parser.add_argument("--run_baseline_eval", action="store_true",
                        help="Run a no-memory baseline evaluation on --eval_index_file only.")
    parser.add_argument("--run_eval_only", action="store_true",
                        help="Evaluate with memory on --eval_index_file only (no training).")

    # Memory
    parser.add_argument("--memory_type", type=str, choices=list(MEMORY_CLS_MAP.keys()), default="raw")
    parser.add_argument("--reme_base_url", type=str, default="http://localhost:8123/",
                        help="ReMe HTTP endpoint base")
    parser.add_argument("--reme_workspace_id", type=str, default=None)
    parser.add_argument("--k_retrieval", type=int, default=1)
    parser.add_argument("--step_retrieval_interval", type=int, default=4,
                        help="Re-query interval (in action steps) for strategy_insight_step memory")

    # Checkpoint for prewarm / BWT eval
    parser.add_argument("--checkpoint_workspace_id", type=str, default=None,
                        help="Checkpoint workspace ID to initialize from (prewarm)")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local checkpoint file path (alternative to checkpoint_workspace_id)")

    # History paths for CL metrics
    parser.add_argument("--history_path", type=str, default="")

    # Logging / evaluation cadence
    parser.add_argument("--output_dir", type=str, default="runs/default")
    parser.add_argument("--train_log", type=str, default="train_log.jsonl")
    parser.add_argument("--eval_log", type=str, default="eval_log.jsonl")
    parser.add_argument("--milestones", type=str, default="8",
                        help="Integer count for evenly spaced milestones, or comma-separated ratios/steps")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_shuffle", action="store_true")
    parser.add_argument("--no_resume", action="store_true",
                        help="Disable auto-resume even if existing logs are found.")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Memory & task builders
# ---------------------------------------------------------------------------

def build_memory(args: argparse.Namespace):
    if args.memory_type != "null":
        memory_cls = MEMORY_CLS_MAP[args.memory_type]
        kwargs = dict(
            reme_base_url=args.reme_base_url,
            reme_workspace_id=args.reme_workspace_id,
            success_only=False,
            k_retrieval=args.k_retrieval,
        )
        if args.memory_type == "strategy_insight_step":
            kwargs["step_retrieval_interval"] = args.step_retrieval_interval
        return memory_cls(**kwargs)
    return NullMemory()


def build_task(task_cls, client_args: Dict, memory) -> object:
    return task_cls(client_args=client_args, n_clients=1, memory=memory)


# ---------------------------------------------------------------------------
# Milestones
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def write_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
    return records


def detect_resume_state(
    *,
    output_dir: Path,
    train_log_path: Path,
    eval_log_path: Path,
    no_resume: bool,
) -> tuple[bool, dict | None, list[dict], set[int]]:
    if no_resume:
        return False, None, [], set()

    args_path = output_dir / "args.json"
    if not (args_path.exists() and train_log_path.exists()):
        return False, None, [], set()

    try:
        if train_log_path.stat().st_size == 0:
            return False, None, [], set()
    except Exception:
        pass

    prev_args = None
    try:
        with args_path.open("r", encoding="utf-8") as f:
            prev_args = json.load(f)
    except Exception:
        prev_args = None

    train_log = read_jsonl(train_log_path)
    if not train_log:
        return False, prev_args, [], set()

    evaluated_steps: set[int] = set()
    if eval_log_path.exists():
        for r in read_jsonl(eval_log_path):
            step = r.get("step")
            if isinstance(step, int):
                evaluated_steps.add(step)

    return True, prev_args, train_log, evaluated_steps


def sanitize_report(report: dict | None) -> dict | None:
    if report is None:
        return None
    cleaned = dict(report)
    experiences = cleaned.pop("experiences", None)
    if experiences is not None:
        cleaned["experiences"] = [
            {
                "reward": getattr(exp, "reward", None),
                "conversation": getattr(exp, "conversation", None),
            }
            for exp in experiences
        ]
    return cleaned


# ---------------------------------------------------------------------------
# Transfer metric reconstruction from raw eval results
# ---------------------------------------------------------------------------

def build_transfer_reports_from_raw_results(
    *,
    evaluator: Evaluator,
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

    # --- Stability (retention ratio) ---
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

    # --- Plasticity (forward transfer) ---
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


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_series(
    series: list[dict],
    value_key: str,
    title: str,
    ylabel: str,
    save_path: Path,
    marker: str | None = "s",
    linestyle: str = "-",
    linewidth: int = 2,
    markersize: int = 6,
    color: str = "orange",
    grid: bool = True,
    max_xticks: int = 10,
):
    if not series:
        return
    x_values = [item["progress"] for item in series]
    y_values = [item[value_key] for item in series]
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_values, marker=marker, linestyle=linestyle,
             linewidth=linewidth, markersize=markersize, color=color, label=value_key)
    plt.xlabel("Training Progress", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.ylim(0, 1)
    if len(x_values) <= max_xticks:
        plt.xticks(x_values)
    plt.legend(fontsize=11)
    if grid:
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[Plot] Saved plot to {save_path}")


def get_remote_env_name(env_server_base: str):
    response = requests.get(f"{env_server_base}/env")
    return response.json()


# ---------------------------------------------------------------------------
# Mode: baseline evaluation (no memory)
# ---------------------------------------------------------------------------

def run_baseline_eval(args: argparse.Namespace, eval_abs_indices: List[int], train_start: int) -> str:
    random.seed(args.seed)

    base_output_dir = Path(args.output_dir)
    baseline_dir = base_output_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    history_path = args.history_path or str(baseline_dir / "baseline_history.json")
    eval_log_path = baseline_dir / "baseline_eval.jsonl"

    eval_indices_rel = [idx - train_start for idx in eval_abs_indices]

    task_cls = TASK_REGISTRY[args.env_name]
    agent = APIAgent(
        api_key=args.api_key, base_url=args.base_url,
        model=args.model, max_tokens=args.max_tokens, top_p=args.top_p,
    )

    train_pool_size = ENV_TRAIN_TEST_IDX[args.env_name]["train"][1] - ENV_TRAIN_TEST_IDX[args.env_name]["train"][0]
    client_args = {
        "env_server_base": args.eval_env_server_base or args.env_server_base,
        "data_len": train_pool_size,
        "is_eval": True,
        "test_data_start_index": ENV_TRAIN_TEST_IDX[args.env_name]["train"][0],
        "timeout": args.timeout,
    }

    memory = NullMemory()
    task = build_task(task_cls, client_args, memory)
    evaluator = Evaluator(agent=agent, tasks=[task])

    gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens, temperature=0.1, top_p=args.top_p,
    )

    _, raw_results = evaluator._run_multiprocess_evaluations(
        idxs=eval_indices_rel,
        generation_config=gen_config,
        max_rounds=args.eval_max_rounds or args.max_rounds,
        use_memory=False,
        enable_memory_storage=False,
        num_processes=args.eval_processes,
    )

    baseline_history: dict[str, dict[str, float]] = {}
    successes: list[float] = []
    for idx_rel, score, success, exp in raw_results:
        successes.append(float(success))
        baseline_history[str(int(idx_rel))] = {"peak_performance": float(success)}
        write_jsonl(eval_log_path, {
            "task_idx": int(idx_rel), "score": float(score), "success": float(success),
            "conversation": getattr(exp, "conversation", None) if exp else None,
        })

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(baseline_history, f, ensure_ascii=False, indent=2)

    sr = sum(successes) / len(successes) if successes else 0.0
    summary_path = baseline_dir / "baseline_eval_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({
            "env_name": args.env_name, "model": args.model,
            "eval_count": len(eval_indices_rel), "success_rate": sr,
            "history_path": history_path,
        }, f, ensure_ascii=False, indent=2)

    print(f"[BaselineEval] Eval count={len(eval_indices_rel)} success_rate={sr:.4f}")
    print(f"[BaselineEval] Saved baseline history to {history_path}")
    return history_path


# ---------------------------------------------------------------------------
# Mode: eval-only with memory (for BWT probes)
# ---------------------------------------------------------------------------

def run_eval_only(args: argparse.Namespace, eval_abs_indices: List[int], train_start: int) -> dict:
    random.seed(args.seed)

    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = base_output_dir / "eval_only"
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_indices_rel = [idx - train_start for idx in eval_abs_indices]

    if args.memory_type != "null" and not getattr(args, "reme_workspace_id", None):
        args.reme_workspace_id = "eval_workspace_" + str(uuid.uuid4())

    if args.memory_type != "null" and (args.checkpoint_workspace_id or args.checkpoint_path):
        print(f"[EvalOnly] Initializing workspace {args.reme_workspace_id} from checkpoint...")
        if args.checkpoint_workspace_id:
            success = init_workspace_from_checkpoint(
                reme_base_url=args.reme_base_url,
                workspace_id=args.reme_workspace_id,
                checkpoint_workspace_id=args.checkpoint_workspace_id,
            )
            if success:
                print(f"[EvalOnly] Workspace initialized from checkpoint: {args.checkpoint_workspace_id}")
            else:
                print("[EvalOnly] Warning: init from checkpoint failed; evaluating with empty workspace.")
        elif args.checkpoint_path:
            success = load_workspace_from_file(
                reme_base_url=args.reme_base_url,
                workspace_id=args.reme_workspace_id,
                checkpoint_path=args.checkpoint_path,
            )
            if success:
                print(f"[EvalOnly] Workspace initialized from file: {args.checkpoint_path}")

    args_payload = dict(args.__dict__)
    args_payload["eval_indices"] = eval_indices_rel
    with open(eval_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(args_payload, f, ensure_ascii=False, indent=4)

    task_cls = TASK_REGISTRY[args.env_name]
    agent = APIAgent(
        api_key=args.api_key, base_url=args.base_url,
        model=args.model, max_tokens=args.max_tokens, top_p=args.top_p,
    )

    train_pool_size = ENV_TRAIN_TEST_IDX[args.env_name]["train"][1] - ENV_TRAIN_TEST_IDX[args.env_name]["train"][0]
    client_args = {
        "env_server_base": args.eval_env_server_base or args.env_server_base,
        "data_len": train_pool_size,
        "is_eval": True,
        "test_data_start_index": ENV_TRAIN_TEST_IDX[args.env_name]["train"][0],
        "timeout": args.timeout,
    }

    memory = build_memory(args)
    task = build_task(task_cls, client_args, memory)
    evaluator = Evaluator(agent=agent, tasks=[task])

    eval_gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens, temperature=0.1, top_p=args.top_p,
    )

    _, raw_results = evaluator._run_multiprocess_evaluations(
        idxs=eval_indices_rel,
        generation_config=eval_gen_config,
        max_rounds=args.eval_max_rounds or ENV_MAX_TURNS[args.env_name],
        use_memory=args.memory_type != "null",
        enable_memory_storage=False,
        num_processes=args.eval_processes,
    )

    successes: list[float] = [float(succ) for _, _, succ, _ in raw_results]
    success_rate = sum(successes) / len(successes) if successes else 0.0

    raw_path = eval_dir / "eval_only_raw_results.jsonl"
    for idx_rel, score, success, exp in raw_results:
        write_jsonl(raw_path, {
            "task_idx": int(idx_rel), "score": float(score), "success": float(success),
            "conversation": getattr(exp, "conversation", None) if exp else None,
        })

    stability_report = None
    plasticity_report = None
    if getattr(args, "history_path", ""):
        if not Path(args.history_path).exists():
            raise ValueError(f"[EvalOnly] history_path does not exist: {args.history_path}")
        stability_report, plasticity_report = build_transfer_reports_from_raw_results(
            evaluator=evaluator,
            history_path=args.history_path,
            candidate_idxs=eval_indices_rel,
            raw_results=raw_results,
            generation_config=eval_gen_config,
            max_rounds=args.eval_max_rounds or ENV_MAX_TURNS[args.env_name],
            num_processes=args.eval_processes,
        )
        stability_report = sanitize_report(stability_report)
        plasticity_report = sanitize_report(plasticity_report)

    summary = {
        "env_name": args.env_name,
        "model": args.model,
        "memory_type": args.memory_type,
        "k_retrieval": getattr(args, "k_retrieval", None),
        "reme_workspace_id": getattr(args, "reme_workspace_id", None),
        "checkpoint_workspace_id": getattr(args, "checkpoint_workspace_id", None),
        "eval_count": len(eval_indices_rel),
        "success_rate": success_rate,
        "stability": stability_report,
        "plasticity": plasticity_report,
    }
    with (eval_dir / "eval_only_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[EvalOnly] success_rate={success_rate:.4f} (n={len(eval_indices_rel)})")
    return summary


# ---------------------------------------------------------------------------
# Mode: online learning (from scratch or prewarm)
# ---------------------------------------------------------------------------

def run_online_learning(
    args: argparse.Namespace,
    train_indices: List[int],
    eval_indices: List[int],
):
    args = argparse.Namespace(**vars(args))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_log_path = output_dir / args.train_log
    eval_log_path = output_dir / args.eval_log

    # --- Auto-resume ---
    should_resume, prev_args, train_log, evaluated_steps = detect_resume_state(
        output_dir=output_dir,
        train_log_path=train_log_path,
        eval_log_path=eval_log_path,
        no_resume=getattr(args, "no_resume", False),
    )

    if should_resume and prev_args and prev_args.get("reme_workspace_id"):
        args.reme_workspace_id = prev_args["reme_workspace_id"]
        print(f"[Resume] Reusing existing ReMe workspace: {args.reme_workspace_id}")
    else:
        args.reme_workspace_id = "task_workspace_" + str(uuid.uuid4())
        should_resume = False

    if should_resume and prev_args:
        saved_train = prev_args.get("train_indices")
        saved_eval = prev_args.get("eval_indices")
        if isinstance(saved_train, list) and all(isinstance(x, int) for x in saved_train):
            train_indices = saved_train
        if isinstance(saved_eval, list) and all(isinstance(x, int) for x in saved_eval):
            eval_indices = saved_eval

    remote_env_name = get_remote_env_name(args.env_server_base)
    assert remote_env_name == args.env_name, \
        f"Remote env name {remote_env_name} does not match {args.env_name}"

    if args.max_rounds is None:
        args.max_rounds = ENV_MAX_TURNS[args.env_name]

    if not args.history_path or not Path(args.history_path).exists():
        raise ValueError("--history_path is required and must point to baseline_history.json")

    print(f"[Setup] Args: {args.__dict__}")

    memory = build_memory(args)

    # Initialize from checkpoint (prewarm) — skip if resuming to avoid duplication
    if (not should_resume) and args.memory_type != "null" and \
       (args.checkpoint_workspace_id or args.checkpoint_path):
        print(f"[Setup] Initializing workspace {args.reme_workspace_id} from checkpoint...")
        if args.checkpoint_workspace_id:
            success = init_workspace_from_checkpoint(
                reme_base_url=args.reme_base_url,
                workspace_id=args.reme_workspace_id,
                checkpoint_workspace_id=args.checkpoint_workspace_id,
            )
            if success:
                print(f"[Setup] Workspace initialized from: {args.checkpoint_workspace_id}")
                memory_count = get_workspace_memory_count(
                    reme_base_url=args.reme_base_url,
                    workspace_id=args.reme_workspace_id,
                )
                if memory_count >= 0:
                    print(f"[Setup] Pre-warmed workspace has {memory_count} memories")
            else:
                print("[Warning] Failed to initialize from checkpoint, starting empty")
        elif args.checkpoint_path:
            success = load_workspace_from_file(
                reme_base_url=args.reme_base_url,
                workspace_id=args.reme_workspace_id,
                checkpoint_path=args.checkpoint_path,
            )
            if success:
                print(f"[Setup] Workspace initialized from file: {args.checkpoint_path}")

    train_start_index = ENV_TRAIN_TEST_IDX[args.env_name]["train"][0]

    # Convert to relative indices if needed
    if train_indices and any(idx >= train_start_index for idx in train_indices):
        train_indices = [idx - train_start_index for idx in train_indices]
        print(f"[Index] Converted train_indices to relative (base={train_start_index})")
    if eval_indices and any(idx >= train_start_index for idx in eval_indices):
        eval_indices = [idx - train_start_index for idx in eval_indices]
        print(f"[Index] Converted eval_indices to relative (base={train_start_index})")

    full_train_indices = list(train_indices)
    full_eval_indices = list(eval_indices)

    # --- Resume bookkeeping ---
    start_step = 1
    if should_resume:
        last_step = 0
        completed_task_idxs: set[int] = set()
        for r in train_log:
            step = r.get("step")
            task_idx = r.get("task_idx")
            if isinstance(step, int):
                last_step = max(last_step, step)
            if isinstance(task_idx, int):
                completed_task_idxs.add(task_idx)

        start_step = last_step + 1
        train_indices = [idx for idx in full_train_indices if idx not in completed_task_idxs]
        print(f"[Resume] {last_step} completed steps; remaining={len(train_indices)}/{len(full_train_indices)}")

    # Save args
    args_payload = dict(args.__dict__)
    args_payload["train_indices"] = full_train_indices
    args_payload["eval_indices"] = full_eval_indices
    with open(output_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(args_payload, f, ensure_ascii=False, indent=4)

    print(f"[Train] {len(train_indices)} training tasks, {len(eval_indices)} eval tasks")
    time.sleep(2)

    task_cls = TASK_REGISTRY[args.env_name]
    agent = APIAgent(
        api_key=args.api_key, base_url=args.base_url,
        model=args.model, max_tokens=args.max_tokens, top_p=args.top_p,
    )

    train_pool_size = ENV_TRAIN_TEST_IDX[args.env_name]["train"][1] - ENV_TRAIN_TEST_IDX[args.env_name]["train"][0]
    train_client_args = {
        "env_server_base": args.train_env_server_base or args.env_server_base,
        "data_len": train_pool_size,
        "is_eval": False,
        "test_data_start_index": train_start_index,
        "timeout": args.timeout,
    }
    eval_client_args = {
        "env_server_base": args.eval_env_server_base or args.env_server_base,
        "data_len": train_pool_size,
        "is_eval": True,
        "test_data_start_index": train_start_index,
        "timeout": args.timeout,
    }

    train_task = build_task(task_cls, train_client_args, memory)
    eval_task = build_task(task_cls, eval_client_args, memory)
    train_evaluator = Evaluator(agent=agent, tasks=[train_task])
    eval_evaluator = Evaluator(agent=agent, tasks=[eval_task])

    train_gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
    )
    eval_gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens, temperature=0.1, top_p=args.top_p,
    )

    effective_train_size = len(full_train_indices)
    milestones = compute_milestones(effective_train_size, args.milestones)
    milestone_set = set(milestones)

    use_memory = args.memory_type != "null"
    eval_max_rounds = ENV_MAX_TURNS[args.env_name]

    if len(train_log) == 0:
        total_success = 0
        cumulative_success = 0
        cumu_success_series = []
    else:
        total_success = sum(record.get("success", 0) for record in train_log)
        cumulative_success = train_log[-1]["cumulative_success"]
        cumu_success_series = [
            {"progress": record["step"], "cumulative_success": record["cumulative_success"]}
            for record in train_log
        ]

    pbar = tqdm(train_indices, desc=f"Training, csr: {cumulative_success:.4f}")
    for step, idx in enumerate(pbar, start=start_step):
        experience = train_evaluator.generate_experience(
            idxs=[idx],
            generation_config=train_gen_config,
            max_rounds=args.max_rounds,
            use_memory=use_memory,
            enable_memory_storage=True,
        )
        reward = experience[0].reward if experience else 0.0
        success = 1 if reward in (1, 100) else 0

        total_success += success
        cumulative_success = total_success / step
        cumu_success_series.append({"progress": step, "cumulative_success": cumulative_success})
        pbar.set_description(f"Training, csr: {cumulative_success:.4f}")

        write_jsonl(train_log_path, {
            "step": step, "task_idx": idx, "reward": reward,
            "success": success, "cumulative_success": cumulative_success,
            "conversation": getattr(experience[0], "conversation", None) if experience else None,
        })

        if step in milestone_set:
            if should_resume and step in evaluated_steps:
                print(f"[Resume] Milestone step={step} already evaluated, skip.")
                continue

            print(f"[Milestone] step={step}/{effective_train_size}")

            if args.memory_type == "null":
                write_jsonl(eval_log_path, {
                    "step": step,
                    "progress": step / max(1, effective_train_size),
                    "stability": {"rr": 1}, "plasticity": {"ft": 0},
                })
                continue

            stability_report = eval_evaluator.stability_analysis(
                history_path=args.history_path,
                idxs=eval_indices,
                generation_config=eval_gen_config,
                baseline_generation_config=eval_gen_config,
                max_rounds=eval_max_rounds,
                num_processes=args.eval_processes,
                use_memory=use_memory,
                enable_memory_storage=False,
            )
            stability_report = sanitize_report(stability_report)
            stability_rr = stability_report.get("rr") if stability_report else None
            print(f"  - Stability RR: {stability_rr}")

            plasticity_report = eval_evaluator.plasticity_analysis(
                history_path=args.history_path,
                idxs=eval_indices,
                generation_config=eval_gen_config,
                baseline_generation_config=eval_gen_config,
                max_rounds=eval_max_rounds,
                num_processes=args.eval_processes,
                use_memory=use_memory,
                enable_memory_storage=False,
            )
            plasticity_report = sanitize_report(plasticity_report)
            plasticity_ft = plasticity_report.get("ft") if plasticity_report else None
            print(f"  - Plasticity FT: {plasticity_ft}")

            test_avg, test_count = compute_test_avg_performance(
                stability_report=stability_report,
                plasticity_report=plasticity_report,
                expected_count=len(eval_indices),
            )
            if test_avg is not None:
                print(f"  - Test avg performance: {test_avg:.4f} (n={test_count})")

            milestone_cnt = int(args.milestones)
            milestone_progresses = [round((1 / milestone_cnt) * (i + 1), 2) for i in range(milestone_cnt)]
            step_progress = step / max(1, effective_train_size)
            closest = sorted(milestone_progresses, key=lambda x: abs(x - step_progress))[0]

            write_jsonl(eval_log_path, {
                "step": step,
                "progress": closest,
                "test_avg_performance": test_avg,
                "test_count": test_count,
                "stability": stability_report,
                "plasticity": plasticity_report,
            })

    # --- Post-training: save metrics and plots ---
    stability_series: list[dict] = []
    plasticity_series: list[dict] = []
    if eval_log_path.exists():
        for line in eval_log_path.open("r", encoding="utf-8"):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            progress = record.get("progress")
            if progress is None:
                continue
            rr = (record.get("stability") or {}).get("rr")
            ft = (record.get("plasticity") or {}).get("ft")
            if rr is not None:
                stability_series.append({"progress": progress, "rr": rr})
            if ft is not None:
                plasticity_series.append({"progress": progress, "ft": ft})

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with (metrics_dir / "stability_series.json").open("w", encoding="utf-8") as f:
        json.dump(stability_series, f, ensure_ascii=False, indent=2)
    with (metrics_dir / "plasticity_series.json").open("w", encoding="utf-8") as f:
        json.dump(plasticity_series, f, ensure_ascii=False, indent=2)
    with (metrics_dir / "cumulative_success_series.json").open("w", encoding="utf-8") as f:
        json.dump(cumu_success_series, f, ensure_ascii=False, indent=2)

    plot_series(stability_series, "rr", "Stability RR", "RR",
                metrics_dir / "stability_rr_curve.png")
    plot_series(plasticity_series, "ft", "Plasticity FT", "FT",
                metrics_dir / "plasticity_ft_curve.png")
    plot_series(cumu_success_series, "cumulative_success",
                "Cumulative Success Rate", "Success Rate",
                metrics_dir / "cumulative_success_rate_curve.png",
                marker=None, linewidth=1, max_xticks=10, grid=False)

    print(f"Training & evaluation completed. Output: {output_dir}")
    return {
        "stability_series": stability_series,
        "plasticity_series": plasticity_series,
        "cumulative_success_series": cumu_success_series,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(args.seed)

    train_start, train_end = ENV_TRAIN_TEST_IDX[args.env_name]["train"]

    if args.max_rounds is None:
        args.max_rounds = ENV_MAX_TURNS[args.env_name]

    # Load custom split indices
    custom_train_abs: list[int] | None = None
    custom_eval_abs: list[int] | None = None
    if getattr(args, "train_index_file", ""):
        raw = load_indices_file(args.train_index_file)
        custom_train_abs = normalize_indices_to_abs(raw, train_start=train_start, train_end=train_end)
        print(f"[Index] Loaded {len(custom_train_abs)} train indices from {args.train_index_file}")
    if getattr(args, "eval_index_file", ""):
        raw = load_indices_file(args.eval_index_file)
        custom_eval_abs = normalize_indices_to_abs(raw, train_start=train_start, train_end=train_end)
        print(f"[Index] Loaded {len(custom_eval_abs)} eval indices from {args.eval_index_file}")

    # --- Baseline eval mode ---
    if getattr(args, "run_baseline_eval", False):
        if not custom_eval_abs:
            raise ValueError("--run_baseline_eval requires --eval_index_file")
        run_baseline_eval(args, eval_abs_indices=custom_eval_abs, train_start=train_start)
        return

    # --- Eval-only mode (BWT probes) ---
    if getattr(args, "run_eval_only", False):
        if not custom_eval_abs:
            raise ValueError("--run_eval_only requires --eval_index_file")
        run_eval_only(args, eval_abs_indices=custom_eval_abs, train_start=train_start)
        return

    # --- Online learning (from scratch or prewarm) ---
    if not custom_train_abs or not custom_eval_abs:
        raise ValueError("Online learning requires both --train_index_file and --eval_index_file.")

    if not args.no_shuffle:
        random.shuffle(custom_train_abs)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    run_online_learning(
        args,
        train_indices=custom_train_abs,
        eval_indices=custom_eval_abs,
    )


if __name__ == "__main__":
    main()
