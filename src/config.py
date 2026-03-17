from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_GYM_ROOT = REPO_ROOT / "AgentGym"
if str(AGENT_GYM_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_GYM_ROOT))

from agentenv.envs import (  # noqa: E402
    AlfWorldTask,
    BabyAITask,
)

TASK_REGISTRY = {
    "alfworld": AlfWorldTask,
    "babyai": BabyAITask,
}

ENV_TRAIN_TEST_IDX = {
    "alfworld": {"train": (0, 2420), "test": (2420, 2620)},
    "babyai": {"train": (0, 810), "test": (811, 900)},
}

ENV_MAX_TURNS = {
    "alfworld": 50,
    "babyai": 20,
}

ENV_PORT = {
    "alfworld": 36002,
    "babyai": 36006,
}
