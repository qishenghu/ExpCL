"""Store raw trajectories directly into vector store as raw_trajectory memories."""

import json
from typing import List

from flowllm.core.context import C
from flowllm.core.op import BaseAsyncOp
from loguru import logger

from reme_ai.schema import Trajectory, Message
from reme_ai.schema.memory import BaseMemory, RawTrajectoryMemory


@C.register_op()
class RawTrajectoryStoreOp(BaseAsyncOp):
    """将单条/多条轨迹直接写入向量库，不做抽象总结。"""

    file_path: str = __file__

    def _messages_to_text(self, messages: List[Message]) -> str:
        """把 messages 序列转为可读文本，保留 role 与内容。"""
        role_map = {
            "Role.SYSTEM": "[SYSTEM]",
            "Role.USER": "[USER]",
            "Role.ASSISTANT": "[ASSISTANT]",
        }
        lines = []
        if len(messages) > 2:
            msg_1 = messages[1]
            content_1 = getattr(msg_1, "content", msg_1.get("content") if isinstance(msg_1, dict) else "")
            if content_1 and 'ok' in content_1.lower():
                # it means the second message is 'Ok...', which means the first msg is system prompt, so we can skip the first two messages.
                messages = messages[2:]
        for msg in messages:
            role = getattr(msg, "role", msg.get("role") if isinstance(msg, dict) else "")
            role = role_map.get(str(role), role)
            content = getattr(msg, "content", msg.get("content") if isinstance(msg, dict) else "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines).strip()

    async def async_execute(self):
        trajectories: list = self.context.get("trajectories", [])
        trajectories: List[Trajectory] = [Trajectory(**x) if isinstance(x, dict) else x for x in trajectories]

        workspace_id: str = self.context.get("workspace_id", "")
        memory_list: List[BaseMemory] = []

        success_only: bool = self.op_params.get("success_only", False)
        success_threshold: float = self.op_params.get("success_threshold", 1.0)
        # print(f"success_only={success_only}, success_threshold={success_threshold}")

        for trajectory in trajectories:
            query = trajectory.metadata.get("query", self.context.get("query", "")).strip()
            if not query:
                raise ValueError("trajectory.metadata.query 不能为空，用于 raw_trajectory 检索键")

            # 仅存成功轨迹（可配置）
            if success_only and trajectory.score < success_threshold:
                logger.info(
                    f"skip raw trajectory, score {trajectory.score:.3f} < threshold {success_threshold:.3f}"
                )
                continue

            trajectory_text = self._messages_to_text(trajectory.messages)

            memory = RawTrajectoryMemory(
                workspace_id=workspace_id,
                when_to_use=query,
                content=trajectory_text,
                author=getattr(self.llm, "model_name", "system"),
                metadata={
                    **trajectory.metadata,
                    "score": trajectory.score,
                    "trajectory_text": trajectory_text,
                },
            )
            memory_list.append(memory)
            logger.info(f"raw trajectory added, query={query}, len={len(trajectory_text.splitlines())} lines")

        self.context.response.answer = json.dumps([x.model_dump() for x in memory_list])
        self.context.response.metadata["memory_list"] = memory_list
