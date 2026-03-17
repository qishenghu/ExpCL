"""Store raw trajectories directly into vector store as raw_trajectory memories."""

import json
from typing import List

from flowllm.core.context import C
from flowllm.core.op import BaseAsyncOp
from flowllm.core.enumeration import Role
from flowllm.core.schema import Message as FlowMessage

from loguru import logger

from reme_ai.schema import Trajectory, Message
from reme_ai.schema.memory import BaseMemory, RawTrajectoryMemory, TaskMemory
from reme_ai.utils.op_utils import merge_messages_content



@C.register_op()
class HybridTrajInsightStoreOp(BaseAsyncOp):
    """将单条/多条轨迹和其对应的任务记忆直接写入向量库，不做抽象总结。"""

    file_path: str = __file__


    async def summary_trajectory(self, trajectory: Trajectory) -> List[BaseMemory]:
        """Extract task memories from a single trajectory.

        Args:
            trajectory: The trajectory to extract memories from

        Returns:
            List of extracted task memories
        """
        execution_process = merge_messages_content(trajectory.messages)
        success_score_threshold: float = self.op_params.get("success_score_threshold", 0.9)
        logger.info(f"success_score_threshold={success_score_threshold}")

        execution_result = "success" if trajectory.score >= success_score_threshold else "fail"
        summary_prompt = self.prompt_format(
            prompt_name="summary_prompt",
            execution_process=execution_process,
            execution_result=execution_result,
            summary_example=self.get_prompt("summary_example"),
        )

        def parse_content(message: Message):
            content = message.content
            memory_list = []
            try:
                if "```" in content:
                    content = content.split("```")[1].strip()

                if content.startswith("json"):
                    content = content.strip("json")

                for exp_dict in json.loads(content):
                    when_to_use = exp_dict.get("when_to_use", "").strip()
                    memory = exp_dict.get("memory", "").strip()
                    if when_to_use and memory:
                        memory_list.append(
                            TaskMemory(
                                workspace_id=self.context.get("workspace_id", ""),
                                when_to_use=when_to_use,
                                content=memory,
                                author=getattr(self.llm, "model_name", "system"),
                            ),
                        )

                return memory_list

            except Exception as e:
                logger.exception(f"parse content failed!\n{content}")
                raise e

        return await self.llm.achat(
            messages=[FlowMessage(role=Role.USER, content=summary_prompt)],
            callback_fn=parse_content,
        )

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
    
    def _build_hybrid_mem_text(self, trajectory_text: str, insight_memories: list) -> str:
        """Build hybrid memory text from trajectory text and insight memories."""
        hybrid_mem_text = ""
        for mem in insight_memories:
            hybrid_mem_text += f"[WHEN TO USE]: {mem.when_to_use}\n[INSIGHT]: {mem.content}\n\n"
        hybrid_mem_text += f"[TRAJECTORY]: {trajectory_text}"
        return hybrid_mem_text.strip()

    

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
            insight_memories = await self.summary_trajectory(trajectory)
            hybrid_mem_text = self._build_hybrid_mem_text(trajectory_text, insight_memories)

            traj_memory = RawTrajectoryMemory(
                workspace_id=workspace_id,
                when_to_use=query,
                content=hybrid_mem_text,
                author=getattr(self.llm, "model_name", "system"),
                metadata={
                    **trajectory.metadata,
                    "score": trajectory.score,
                },
            )
            memory_list.append(traj_memory)
            logger.info(f"hybrid memory added, query={query}")

        self.context.response.answer = json.dumps([x.model_dump() for x in memory_list])
        self.context.response.metadata["memory_list"] = memory_list
