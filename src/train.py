from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import List

from tqdm import tqdm
from transformers.generation.configuration_utils import GenerationConfig

from src.config import TASK_REGISTRY, ENV_TRAIN_TEST_IDX, ENV_MAX_TURNS
from src.memory import (
    build_memory, build_task,
    init_workspace_from_checkpoint, load_workspace_from_file, get_workspace_memory_count,
)
from src.io_utils import (
    write_jsonl, detect_resume_state, sanitize_report, plot_series, get_remote_env_name,
)
from src.metrics import compute_milestones, compute_test_avg_performance

from agentenv.controller import APIAgent, Evaluator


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

    if train_indices and any(idx >= train_start_index for idx in train_indices):
        train_indices = [idx - train_start_index for idx in train_indices]
        print(f"[Index] Converted train_indices to relative (base={train_start_index})")
    if eval_indices and any(idx >= train_start_index for idx in eval_indices):
        eval_indices = [idx - train_start_index for idx in eval_indices]
        print(f"[Index] Converted eval_indices to relative (base={train_start_index})")

    full_train_indices = list(train_indices)
    full_eval_indices = list(eval_indices)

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
