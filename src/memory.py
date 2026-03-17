from __future__ import annotations

import argparse
from typing import Dict

import src.config  # noqa: F401

from agentenv.controller import MEMORY_CLS_MAP
from agentenv.controller.memory import NullMemory
from agentenv.controller.reme_memory import (
    init_workspace_from_checkpoint,
    load_workspace_from_file,
    get_workspace_memory_count,
)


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
