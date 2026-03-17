"""Operation for updating the vector store with memory changes."""

import asyncio
import json
from typing import Dict, List

from flowllm.core.context import C
from flowllm.core.op import BaseAsyncOp
from flowllm.core.schema import VectorNode
from loguru import logger

from reme_ai.schema.memory import BaseMemory


# 全局锁字典，用于按 workspace_id 进行并发控制
_workspace_locks: Dict[str, asyncio.Lock] = {}
_locks_lock: asyncio.Lock = None


def _get_locks_lock() -> asyncio.Lock:
    """获取用于保护锁字典的锁，延迟初始化以确保在事件循环中创建。
    
    Returns:
        用于保护锁字典的异步锁
    """
    global _locks_lock
    if _locks_lock is None:
        _locks_lock = asyncio.Lock()
    return _locks_lock


@C.register_op()
class UpdateVectorStoreOp(BaseAsyncOp):
    """Operation that synchronizes memory changes with the vector store.

    This operation performs the actual database operations: deleting old
    memories and inserting new/updated ones. It reads the lists of memories
    to delete and insert from the context response metadata.
    
    This operation uses workspace-level locks to prevent concurrent write
    conflicts when multiple requests try to write to the same JSONL file.
    """

    async def _get_workspace_lock(self, workspace_id: str) -> asyncio.Lock:
        """获取指定 workspace 的锁，如果不存在则创建。
        
        Args:
            workspace_id: 工作空间 ID
            
        Returns:
            该 workspace 对应的异步锁
        """
        locks_lock = _get_locks_lock()
        async with locks_lock:
            if workspace_id not in _workspace_locks:
                _workspace_locks[workspace_id] = asyncio.Lock()
            return _workspace_locks[workspace_id]

    async def async_execute(self):
        """Execute the vector store update operation.

        Performs batch operations on the vector store:
        1. Deletes memories specified in deleted_memory_ids
        2. Inserts new or updated memories from memory_list

        The operation reads from response.metadata and performs the actual
        database operations. Results are stored back in response.metadata.

        Expected context attributes:
            workspace_id: The workspace ID to update.

        Expected response.metadata:
            deleted_memory_ids: List of memory IDs to delete from vector store.
            memory_list: List of BaseMemory objects to insert into vector store.

        Sets context attributes:
            response.metadata["update_result"]: Dictionary with deletion and
                insertion counts.
        """
        workspace_id: str = self.context.workspace_id

        # 获取该 workspace 的锁，确保同一 workspace 的写入操作串行执行
        workspace_lock = await self._get_workspace_lock(workspace_id)
        
        async with workspace_lock:
            deleted_memory_ids: List[str] = self.context.response.metadata.get("deleted_memory_ids", [])
            if deleted_memory_ids:
                await self.vector_store.async_delete(node_ids=deleted_memory_ids, workspace_id=workspace_id)
                logger.info(f"delete memory_ids={json.dumps(deleted_memory_ids, indent=2)}")

            insert_memory_list: List[BaseMemory] = self.context.response.metadata.get("memory_list", [])
            if insert_memory_list:
                insert_nodes: List[VectorNode] = [x.to_vector_node() for x in insert_memory_list]
                await self.vector_store.async_insert(nodes=insert_nodes, workspace_id=workspace_id)
                logger.info(f"insert insert_node.size={len(insert_nodes)}")

            # Store results in context
            self.context.response.metadata["update_result"] = {
                "deleted_count": len(deleted_memory_ids) if deleted_memory_ids else 0,
                "inserted_count": len(insert_memory_list) if insert_memory_list else 0,
            }
