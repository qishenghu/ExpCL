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
