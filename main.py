#!/usr/bin/env python3
"""
Online learning + evaluation for memory-augmented LLM agents.

Modes:
  - Online learning (default): train on --train_index_file, evaluate at milestones on --eval_index_file.
  - Baseline evaluation (--run_baseline_eval): no-memory evaluation on --eval_index_file only.
  - Eval-only (--run_eval_only): evaluate with memory on --eval_index_file only (no training).
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from src.config import TASK_REGISTRY, ENV_TRAIN_TEST_IDX, ENV_MAX_TURNS
from src.data import load_indices_file, normalize_indices_to_abs
from src.evaluate import run_baseline_eval, run_eval_only
from src.train import run_online_learning
from src.memory import MEMORY_CLS_MAP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Online learning + evaluation for memory-augmented LLM agents"
    )

    parser.add_argument("--env_name", type=str, choices=TASK_REGISTRY.keys(), default="alfworld")
    parser.add_argument("--env_server_base", type=str, required=True,
                        help="Environment server base url, e.g. http://127.0.0.1:36002")
    parser.add_argument("--train_env_server_base", type=str, default=None)
    parser.add_argument("--eval_env_server_base", type=str, default=None)
    parser.add_argument("--train_size", type=int, default=200)
    parser.add_argument("--timeout", type=int, default=300)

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

    parser.add_argument("--train_index_file", type=str, default="",
                        help='JSON index file for training set, format: [{"item_id":"alfworld_1682"}, ...]')
    parser.add_argument("--eval_index_file", type=str, default="",
                        help='JSON index file for eval/test set')
    parser.add_argument("--run_baseline_eval", action="store_true",
                        help="Run a no-memory baseline evaluation on --eval_index_file only.")
    parser.add_argument("--run_eval_only", action="store_true",
                        help="Evaluate with memory on --eval_index_file only (no training).")

    parser.add_argument("--memory_type", type=str, choices=list(MEMORY_CLS_MAP.keys()), default="raw")
    parser.add_argument("--reme_base_url", type=str, default="http://localhost:8123/",
                        help="ReMe HTTP endpoint base")
    parser.add_argument("--reme_workspace_id", type=str, default=None)
    parser.add_argument("--k_retrieval", type=int, default=1)
    parser.add_argument("--step_retrieval_interval", type=int, default=4,
                        help="Re-query interval (in action steps) for strategy_insight_step memory")

    parser.add_argument("--checkpoint_workspace_id", type=str, default=None,
                        help="Checkpoint workspace ID to initialize from (prewarm)")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local checkpoint file path (alternative to checkpoint_workspace_id)")

    parser.add_argument("--history_path", type=str, default="")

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


def main():
    args = parse_args()
    random.seed(args.seed)

    train_start, train_end = ENV_TRAIN_TEST_IDX[args.env_name]["train"]

    if args.max_rounds is None:
        args.max_rounds = ENV_MAX_TURNS[args.env_name]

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

    if getattr(args, "run_baseline_eval", False):
        if not custom_eval_abs:
            raise ValueError("--run_baseline_eval requires --eval_index_file")
        run_baseline_eval(args, eval_abs_indices=custom_eval_abs, train_start=train_start)
        return

    if getattr(args, "run_eval_only", False):
        if not custom_eval_abs:
            raise ValueError("--run_eval_only requires --eval_index_file")
        run_eval_only(args, eval_abs_indices=custom_eval_abs, train_start=train_start)
        return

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
