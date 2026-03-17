"""Memory deduplication operation for task memory management.

This module provides operations to remove duplicate or highly similar task
memories by comparing embeddings and calculating similarity scores.
"""

from typing import List

from flowllm.core.context import C
from flowllm.core.op import BaseAsyncOp
from loguru import logger

from reme_ai.schema.memory import BaseMemory, TaskMemory, RawTrajectoryMemory



@C.register_op()
class HybridAggregateOp(BaseAsyncOp):
    """Aggregate hybrid task memories.

    Aggregate different insights of same task + trajectory into a single memory.

    This operation aggregates hybrid task memories by combining them into a single memory.
    """

    file_path: str = __file__

    async def async_execute(self):
        """Aggregate hybrid task memories"""
        # Get task memories to aggregate
        task_memories: List[BaseMemory] = self.context.response.metadata.get("memory_list", [])

        if not task_memories:
            logger.info("No task memories found for deduplication")
            return

        logger.info(f"Starting deduplication for {len(task_memories)} task memories")

        # Perform deduplication
        aggregated_task_memories = await self._aggregate_task_memories(task_memories)

        logger.info(
            f"Aggregation complete: {len(aggregated_task_memories)} aggregated "
            f"task memories out of {len(task_memories)}",
        )

        # Update context
        self.context.response.metadata["memory_list"] = aggregated_task_memories

    async def _aggregate_task_memories(self, task_memories: List[BaseMemory]) -> List[BaseMemory]:
        """Aggregate hybrid task memories that has same task query"""
        aggregation = {}
        aggregated_memories = []
        if not task_memories:
            return task_memories
        
        for mem in task_memories:
            task_query = mem.metadata.get("query", "")
            assert task_query, "task query is required"
            if task_query not in aggregation:
                aggregation[task_query] = []
            aggregation[task_query].append(mem)
        
        for task_query, mems in aggregation.items():
            when_to_use = task_query # use task query as when to use
            content = ""
            for mem in mems:
                content += f"[WHEN TO USE]: {mem.when_to_use}\n[INSIGHT]: {mem.content}\n\n"
            trajectory_text = mems[0].metadata.get("trajectory_text", "")
            assert trajectory_text, "trajectory text is required"
            content += f"[TRAJECTORY]: {trajectory_text}"
            memory = RawTrajectoryMemory(
                workspace_id=self.context.get("workspace_id", ""),
                when_to_use=when_to_use,
                content=content,
                author=getattr(self.llm, "model_name", "system"),
                metadata={
                    **mems[0].metadata,
                }
            )
            aggregated_memories.append(memory)

        return aggregated_memories
