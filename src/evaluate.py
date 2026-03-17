from __future__ import annotations

import argparse
import json
import random
import uuid
from pathlib import Path
from typing import List

from transformers.generation.configuration_utils import GenerationConfig

from src.config import TASK_REGISTRY, ENV_TRAIN_TEST_IDX, ENV_MAX_TURNS
from src.memory import (
    build_memory, build_task, NullMemory,
    init_workspace_from_checkpoint, load_workspace_from_file,
)
from src.io_utils import write_jsonl, sanitize_report
from src.metrics import build_transfer_reports_from_raw_results

from agentenv.controller import APIAgent, Evaluator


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
