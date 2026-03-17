"""
ReMe 版 RawMemory：通过 HTTP 调用 ReMe 服务存/取原始轨迹。
"""

from __future__ import annotations

import json
from typing import List, Optional

import requests

from .memory import BaseMemory, MemoryItem, NullMemory
from .types import ExperienceOutput, APIExperienceOutput


def init_workspace_from_checkpoint(
    reme_base_url: str,
    workspace_id: str,
    checkpoint_workspace_id: str,
    timeout: int = 600,
) -> bool:
    """
    从checkpoint workspace初始化新的workspace。
    
    通过调用ReMe的vector_store copy action，将checkpoint_workspace_id的数据
    复制到workspace_id，实现预热记忆池的初始化，而不修改原始checkpoint。
    
    Args:
        reme_base_url: ReMe服务的base URL
        workspace_id: 新的workspace ID（目标）
        checkpoint_workspace_id: checkpoint workspace ID（源）
        timeout: 请求超时时间
        
    Returns:
        bool: 是否成功初始化
    """
    url = reme_base_url.rstrip("/") + "/vector_store"
    payload = {
        "workspace_id": workspace_id,
        "action": "copy",
        "src_workspace_id": checkpoint_workspace_id,
    }
    
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code != 200:
            print(f"[Warning] Failed to copy workspace from {checkpoint_workspace_id} to {workspace_id}: {resp.text}")
            return False
        print(f"[Info] Successfully initialized workspace {workspace_id} from checkpoint {checkpoint_workspace_id}")
        return True
    except Exception as e:
        print(f"[Warning] Failed to copy workspace: {e}")
        return False


def load_workspace_from_file(
    reme_base_url: str,
    workspace_id: str,
    checkpoint_path: str,
    timeout: int = 300,
) -> bool:
    """
    从本地文件加载workspace数据。
    
    通过调用ReMe的vector_store load action，将本地文件的数据
    加载到workspace_id，实现预热记忆池的初始化。
    
    Args:
        reme_base_url: ReMe服务的base URL
        workspace_id: 目标workspace ID
        checkpoint_path: 本地checkpoint文件路径（通常是jsonl文件）
        timeout: 请求超时时间
        
    Returns:
        bool: 是否成功加载
    """
    url = reme_base_url.rstrip("/") + "/vector_store"
    payload = {
        "workspace_id": workspace_id,
        "action": "load",
        "path": checkpoint_path,
    }
    
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code != 200:
            print(f"[Warning] Failed to load workspace from {checkpoint_path} to {workspace_id}: {resp.text}")
            return False
        print(f"[Info] Successfully loaded workspace {workspace_id} from file {checkpoint_path}")
        return True
    except Exception as e:
        print(f"[Warning] Failed to load workspace: {e}")
        return False


def get_workspace_memory_count(
    reme_base_url: str,
    workspace_id: str,
    timeout: int = 300,
) -> int:
    """
    获取workspace中的memory数量。
    
    通过调用ReMe的vector_store list action获取workspace中所有memory，
    然后返回数量。
    
    Args:
        reme_base_url: ReMe服务的base URL
        workspace_id: workspace ID
        timeout: 请求超时时间
        
    Returns:
        int: memory数量，失败时返回-1
    """
    url = reme_base_url.rstrip("/") + "/vector_store"
    payload = {
        "workspace_id": workspace_id,
        "action": "list",
    }
    
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code != 200:
            print(f"[Warning] Failed to list workspace {workspace_id}: {resp.text}")
            return -1
        
        data = resp.json()
        # action_result 是一个字符串化的列表，需要解析
        action_result = data.get("metadata", {}).get("action_result", "[]")
        
        # 尝试解析为列表并获取长度
        try:
            # action_result 可能是字符串形式的列表
            if isinstance(action_result, str):
                # 检查是否是列表的字符串表示
                if action_result.startswith("["):
                    import ast
                    memory_list = ast.literal_eval(action_result)
                    return len(memory_list)
                else:
                    return 0
            elif isinstance(action_result, list):
                return len(action_result)
            else:
                return 0
        except (ValueError, SyntaxError) as e:
            print(f"[Warning] Failed to parse action_result: {e}")
            return -1
            
    except Exception as e:
        print(f"[Warning] Failed to get workspace memory count: {e}")
        return -1


class RawMemory(BaseMemory):
    """
    RawMemory（ReMe 实现）：
    - 存储：调用 ReMe 的 store_raw_trajectory / store_raw_trajectory_only_success
      将 conversation 直接作为 messages 发送，query 作为索引键。
    - 检索：调用 retrieve_raw_trajectory，通过 query 取回原始轨迹文本。
    """

    def __init__(
        self,
        reme_base_url: str = "http://localhost:8123/",
        reme_workspace_id: str = "task_workspace",
        success_only: bool = True,
        k_retrieval: int = 1,
        store_flow_name: str | None = None,
    ):
        super().__init__()
        self.type = "raw"
        self.base_url = reme_base_url.rstrip("/") + "/"
        self.workspace_id = reme_workspace_id
        self.success_only = success_only
        self.k_retrieval = k_retrieval
        self.store_flow_name = store_flow_name

    def _to_messages(self, conversation: List) -> List[dict]:
        """将 conversation 转为 role/content 列表，保持原顺序。"""
        msgs = []
        for msg in conversation:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
            else:
                role = getattr(msg, "role", getattr(msg, "from", ""))
                content = getattr(msg, "content", getattr(msg, "value", ""))
            if 'Below are some experiences that may be relevant' in content:
                continue  # skip injected experience
            msgs.append({"role": role, "content": content})
        return msgs

    def _store_endpoint(self) -> str:
        if self.store_flow_name:
            return self.store_flow_name
        return (
            "store_raw_trajectory_only_success"
            if self.success_only
            else "store_raw_trajectory"
        )

    def _post(self, path: str, payload: dict):
        url = self.base_url + path
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f"ReMe call failed {url}, code={resp.status_code}, text={resp.text}")
        return resp

    def store(self, experience: ExperienceOutput | APIExperienceOutput, task_query: str, task_idx: int):
        if not self._storage_enabled:
            return

        # score 用 reward；ReMe 的 success_only/threshold 在 flow 层处理
        score = getattr(experience, "reward", 0) if hasattr(experience, "reward") else experience.reward
        messages = self._to_messages(experience.conversation)

        payload = {
            "workspace_id": self.workspace_id,
            "trajectories": [
                {
                    "messages": messages,
                    "score": score,
                    "metadata": {"query": task_query, "task_index": task_idx},
                }
            ],
        }

        self._post(self._store_endpoint(), payload)

    def retrieve(self, task_query: str, k: int = 3) -> List[MemoryItem]:
        # 如果success_only=True，需要检索更多数据来过滤
        # 因为过滤后可能不够k个
        fetch_k = top_k = min(self.k_retrieval, k)
        if self.success_only:
            fetch_k = max(top_k * 3, 100)  # 多检索一些以便过滤后仍有足够数量
        
        payload = {
            "workspace_id": self.workspace_id,
            "query": task_query,
            "top_k": fetch_k,
        }
        resp = self._post("retrieve_raw_trajectory", payload)
        data = resp.json()
        mems = data.get("metadata", {}).get("memory_list", [])

        results = []
        for idx, mem in enumerate(mems):
            metadata = mem.get("metadata", {})
            score = metadata.get('score', 0)
            
            # 如果success_only=True，只返回score=1.0的记录
            if self.success_only and score != 1.0:
                print(f"[RawMemory] Skipping retrieved memory unit {idx} because score is {score}")
                continue
            
            traj_text = metadata.get("trajectory_text", mem.get("content", ""))
            query = metadata.get('query', task_query)
            result = "Success" if score == 1.0 else "Failure"
            exp_str = f"[TASK]: {query}\n[TRAJECTORY]: \n{traj_text}\n[RESULT]: {result}"
            results.append(MemoryItem(content=exp_str, metadata=metadata))
            print(f"[RawMemory] Added retrieved memory unit {idx} to results")
            
            # 达到所需数量后停止
            if len(results) >= top_k:
                break
                
        return results






class StrategyMemory(BaseMemory):
    """
    StrategyMemory（ReMe 实现）：
    - 存储：调用 ReMe 的 store_task_memory，将 strategy 直接作为 messages 发送，query 作为索引键。
    - 检索：调用 retrieve_task_memory_vanilla，通过 query 取回 when_to_use 和 insight 文本。
    """

    def __init__(
        self,
        reme_base_url: str = "http://localhost:8123/",
        reme_workspace_id: str = "task_workspace",
        success_only: bool = True,
        k_retrieval: int = 1,
        store_flow_name: str | None = None,
    ):
        super().__init__()
        self.type = "strategy"
        self.base_url = reme_base_url.rstrip("/") + "/"
        self.workspace_id = reme_workspace_id
        self.success_only = success_only
        self.k_retrieval = k_retrieval
        self.store_flow_name = store_flow_name

    def _to_messages(self, conversation: List) -> List[dict]:
        """将 conversation 转为 role/content 列表，保持原顺序。"""
        msgs = []
        for msg in conversation:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
            else:
                role = getattr(msg, "role", getattr(msg, "from", ""))
                content = getattr(msg, "content", getattr(msg, "value", ""))
            if 'Below are some experiences that may be relevant' in content:
                continue  # skip injected experience
            msgs.append({"role": role, "content": content})
        return msgs

    def _store_endpoint(self) -> str:
        if self.store_flow_name:
            return self.store_flow_name
        return (
            "store_insights_aggregate_only_success"
            if self.success_only
            else "store_insights_aggregate"
        )

    def _post(self, path: str, payload: dict):
        url = self.base_url + path
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f"ReMe call failed {url}, code={resp.status_code}, text={resp.text}")
        return resp

    def store(self, experience: ExperienceOutput | APIExperienceOutput, task_query: str, task_idx: int):
        if not self._storage_enabled:
            return

        # score 用 reward；ReMe 的 success_only/threshold 在 flow 层处理
        score = getattr(experience, "reward", 0) if hasattr(experience, "reward") else experience.reward
        messages = self._to_messages(experience.conversation)

        payload = {
            "workspace_id": self.workspace_id,
            "trajectories": [
                {
                    "messages": messages,
                    "score": score,
                    "metadata": {"query": task_query, "task_index": task_idx},
                }
            ],
        }

        self._post(self._store_endpoint(), payload)

    def retrieve(self, task_query: str, k: int = 3) -> List[MemoryItem]:
        # 如果success_only=True，需要检索更多数据来过滤
        fetch_k = top_k = min(self.k_retrieval, k)
        if self.success_only:
            fetch_k = max(top_k * 3, 100)
        
        payload = {
            "workspace_id": self.workspace_id,
            "query": task_query,
            "top_k": fetch_k,
        }
        resp = self._post("retrieve_insights_aggregate", payload)
        data = resp.json()
        mems = data.get("metadata", {}).get("memory_list", [])

        results = []
        for mem in mems:
            metadata = mem.get("metadata", {})
            score = metadata.get('score', 0)
            
            # 如果success_only=True，只返回score=1.0的记录
            if self.success_only and score != 1.0:
                continue
            
            when_to_use = mem.get("when_to_use", "")
            exp_text = mem.get("content", "")
            query = metadata.get('query', task_query)
            result = "Success" if score == 1.0 else "Failure"
            exp_str = f"[TASK]: {query}\n{exp_text}\n[RESULT]: {result}\n\n"

            results.append(MemoryItem(content=exp_str, metadata=metadata))
            
            if len(results) >= top_k:
                break
                
        return results



class StrategyRewriteMemory(BaseMemory):
    """
    StrategyRewriteMemory（ReMe 实现）：
    - 存储：调用 ReMe 的 store_task_memory，将 strategy 直接作为 messages 发送，query 作为索引键。
    - 检索：调用 retrieve_task_memory_vanilla_rewrite, 通过 query 取回针对当前query的rewritten insight 文本。
    """

    def __init__(
        self,
        reme_base_url: str = "http://localhost:8123/",
        reme_workspace_id: str = "task_workspace",
        success_only: bool = True,
        k_retrieval: int = 1,
        store_flow_name: str | None = None,
    ):
        super().__init__()
        self.type = "strategy_rewrite"
        self.base_url = reme_base_url.rstrip("/") + "/"
        self.workspace_id = reme_workspace_id
        self.success_only = success_only
        self.k_retrieval = k_retrieval
        self.store_flow_name = store_flow_name

    def _to_messages(self, conversation: List) -> List[dict]:
        """将 conversation 转为 role/content 列表，保持原顺序。"""
        msgs = []
        for msg in conversation:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
            else:
                role = getattr(msg, "role", getattr(msg, "from", ""))
                content = getattr(msg, "content", getattr(msg, "value", ""))
            if 'Below are some experiences that may be relevant' in content:
                continue  # skip injected experience
            msgs.append({"role": role, "content": content})
        return msgs

    def _store_endpoint(self) -> str:
        if self.store_flow_name:
            return self.store_flow_name
        return (
            "store_insights_aggregate_only_success"
            if self.success_only
            else "store_insights_aggregate"
        )

    def _post(self, path: str, payload: dict):
        url = self.base_url + path
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f"ReMe call failed {url}, code={resp.status_code}, text={resp.text}")
        return resp

    def store(self, experience: ExperienceOutput | APIExperienceOutput, task_query: str, task_idx: int):
        if not self._storage_enabled:
            return

        # score 用 reward；ReMe 的 success_only/threshold 在 flow 层处理
        score = getattr(experience, "reward", 0) if hasattr(experience, "reward") else experience.reward
        messages = self._to_messages(experience.conversation)

        payload = {
            "workspace_id": self.workspace_id,
            "trajectories": [
                {
                    "messages": messages,
                    "score": score,
                    "metadata": {"query": task_query, "task_index": task_idx},
                }
            ],
        }

        self._post(self._store_endpoint(), payload)

    def retrieve(self, task_query: str, k: int = 3) -> List[MemoryItem]:
        top_k = min(self.k_retrieval, k)
        payload = {
            "workspace_id": self.workspace_id,
            "query": task_query,
            "top_k": top_k,
        }
        resp = self._post("retrieve_insights_rewrite", payload)
        data = resp.json()
        rewritten_insight = data.get("answer", "")

        results = []
        exp_text = f"[EXPERIENCE]: {rewritten_insight}"
        results.append(MemoryItem(content=exp_text, metadata={}))
        return results



class HybridTrajInsightMemory(BaseMemory):
    """
    HybridTrajInsightMemory（ReMe 实现）：
    - 存储：调用 ReMe 的 store_hybrid_traj_insight / store_hybrid_traj_insight_only_success
      将 conversation 直接作为 messages 发送，query 作为索引键。
    - 检索：调用 retrieve_hybrid_traj_insight，通过 query 取回原始轨迹文本。
    """

    def __init__(
        self,
        reme_base_url: str = "http://localhost:8123/",
        reme_workspace_id: str = "task_workspace",
        success_only: bool = True,
        k_retrieval: int = 1,
        store_flow_name: str | None = None,
    ):
        super().__init__()
        self.type = "hybrid_traj_insight"
        self.base_url = reme_base_url.rstrip("/") + "/"
        self.workspace_id = reme_workspace_id
        self.success_only = success_only
        self.k_retrieval = k_retrieval
        self.store_flow_name = store_flow_name

    def _to_messages(self, conversation: List) -> List[dict]:
        """将 conversation 转为 role/content 列表，保持原顺序。"""
        msgs = []
        for msg in conversation:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
            else:
                role = getattr(msg, "role", getattr(msg, "from", ""))
                content = getattr(msg, "content", getattr(msg, "value", ""))
            if 'Below are some experiences that may be relevant' in content:
                continue  # skip injected experience
            msgs.append({"role": role, "content": content})
        return msgs

    def _store_endpoint(self) -> str:
        if self.store_flow_name:
            return self.store_flow_name
        return (
            "store_hybrid_traj_insight_only_success"
            if self.success_only
            else "store_hybrid_traj_insight"
        )


    def _post(self, path: str, payload: dict):
        url = self.base_url + path
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f"ReMe call failed {url}, code={resp.status_code}, text={resp.text}")
        return resp

    def store(self, experience: ExperienceOutput | APIExperienceOutput, task_query: str, task_idx: int):
        if not self._storage_enabled:
            return

        # score 用 reward；ReMe 的 success_only/threshold 在 flow 层处理
        score = getattr(experience, "reward", 0) if hasattr(experience, "reward") else experience.reward
        messages = self._to_messages(experience.conversation)

        payload = {
            "workspace_id": self.workspace_id,
            "trajectories": [
                {
                    "messages": messages,
                    "score": score,
                    "metadata": {"query": task_query, "task_index": task_idx},
                }
            ],
        }

        self._post(self._store_endpoint(), payload)
    
    def store_batch(self, experiences: List[tuple[ExperienceOutput | APIExperienceOutput, str, int]]):
        """
        批量存储多个经验
        
        Args:
            experiences: List of (experience, task_query, task_idx) tuples
        """
        if not self._storage_enabled or not experiences:
            return
        
        trajectories = []
        for experience, task_query, task_idx in experiences:
            score = getattr(experience, "reward", 0) if hasattr(experience, "reward") else experience.reward
            messages = self._to_messages(experience.conversation)
            trajectories.append({
                "messages": messages,
                "score": score,
                "metadata": {"query": task_query, "task_index": task_idx},
            })
        
        payload = {
            "workspace_id": self.workspace_id,
            "trajectories": trajectories,
        }
        
        self._post(self._store_endpoint(), payload)

    def retrieve(self, task_query: str, k: int = 3) -> List[MemoryItem]:
        # 如果success_only=True，需要检索更多数据来过滤
        fetch_k = top_k = min(self.k_retrieval, k)
        if self.success_only:
            fetch_k = max(top_k * 3, 100)
        
        payload = {
            "workspace_id": self.workspace_id,
            "query": task_query,
            "top_k": fetch_k,
        }
        resp = self._post("retrieve_hybrid_traj_insight", payload)
        data = resp.json()
        mems = data.get("metadata", {}).get("memory_list", [])

        results = []
        for mem in mems:
            metadata = mem.get("metadata", {})
            score = metadata.get('score', 0)
            
            # 如果success_only=True，只返回score=1.0的记录
            if self.success_only and score != 1.0:
                continue
            
            exp_text = mem.get("content", "") or ""
            trajectory_text = metadata.get("trajectory_text", "") or ""
            query = metadata.get('query', task_query)
            result = "Success" if score == 1.0 else "Failure"
            # NOTE:
            # - For hybrid memories stored via ReMe HybridAggregateOp, `exp_text` already contains
            #   the full aggregated insight AND the "[TRAJECTORY]: ..." block.
            # - For robustness across different store/retrieve flows, only append trajectory_text
            #   if it's not already included in exp_text.
            if trajectory_text and ("[TRAJECTORY]" not in exp_text) and (trajectory_text not in exp_text):
                exp_str = f"[TASK]: {query}\n{exp_text}\n[TRAJECTORY]: {trajectory_text}\n\n[RESULT]: {result}"
            else:
                exp_str = f"[TASK]: {query}\n{exp_text}\n\n[RESULT]: {result}"
            results.append(MemoryItem(content=exp_str, metadata=metadata))
            
            if len(results) >= top_k:
                break
                
        return results



class StrategyInsightMemory(BaseMemory):
    """
    StrategyInsightMemory (ReMe implementation) — Chapter 2 Cond-Ind:
    Each insight is stored as an INDIVIDUAL memory unit (no aggregation).
    The key for each unit is the LLM-extracted when_to_use, enabling
    finer-grained BM25 matching compared to task-level aggregated units.

    - Store: store_insights_individual_only_success (skips InsightsAggregateOp)
    - Retrieve: retrieve_insights_individual (BM25 against individual insights)
    """

    def __init__(
        self,
        reme_base_url: str = "http://localhost:8123/",
        reme_workspace_id: str = "task_workspace",
        success_only: bool = True,
        k_retrieval: int = 3,
        store_flow_name: str | None = None,
    ):
        super().__init__()
        self.type = "strategy_insight"
        self.base_url = reme_base_url.rstrip("/") + "/"
        self.workspace_id = reme_workspace_id
        self.success_only = success_only
        self.k_retrieval = k_retrieval
        self.store_flow_name = store_flow_name

    def _to_messages(self, conversation: List) -> List[dict]:
        msgs = []
        for msg in conversation:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
            else:
                role = getattr(msg, "role", getattr(msg, "from", ""))
                content = getattr(msg, "content", getattr(msg, "value", ""))
            if 'Below are some experiences that may be relevant' in content:
                continue
            msgs.append({"role": role, "content": content})
        return msgs

    def _store_endpoint(self) -> str:
        if self.store_flow_name:
            return self.store_flow_name
        return (
            "store_insights_individual_only_success"
            if self.success_only
            else "store_insights_individual"
        )

    def _post(self, path: str, payload: dict):
        url = self.base_url + path
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f"ReMe call failed {url}, code={resp.status_code}, text={resp.text}")
        return resp

    def store(self, experience: ExperienceOutput | APIExperienceOutput, task_query: str, task_idx: int):
        if not self._storage_enabled:
            return

        score = getattr(experience, "reward", 0) if hasattr(experience, "reward") else experience.reward
        messages = self._to_messages(experience.conversation)

        payload = {
            "workspace_id": self.workspace_id,
            "trajectories": [
                {
                    "messages": messages,
                    "score": score,
                    "metadata": {"query": task_query, "task_index": task_idx},
                }
            ],
        }

        self._post(self._store_endpoint(), payload)

    def retrieve(self, task_query: str, k: int = 3) -> List[MemoryItem]:
        fetch_k = top_k = min(self.k_retrieval, k)
        if self.success_only:
            fetch_k = max(top_k * 3, 100)

        payload = {
            "workspace_id": self.workspace_id,
            "query": task_query,
            "top_k": fetch_k,
        }
        resp = self._post("retrieve_insights_individual", payload)
        data = resp.json()
        mems = data.get("metadata", {}).get("memory_list", [])

        results = []
        for mem in mems:
            metadata = mem.get("metadata", {})
            score = metadata.get('score', 0)

            if self.success_only and score != 1.0:
                continue

            when_to_use = mem.get("when_to_use", "")
            exp_text = mem.get("content", "")
            query = metadata.get('query', task_query)
            result = "Success" if score == 1.0 else "Failure"
            exp_str = f"[WHEN TO USE]: {when_to_use}\n[INSIGHT]: {exp_text}\n[SOURCE TASK]: {query}\n[RESULT]: {result}\n"

            results.append(MemoryItem(content=exp_str, metadata=metadata))

            if len(results) >= top_k:
                break

        return results


class StrategyInsightStepMemory(StrategyInsightMemory):
    """
    StrategyInsightStepMemory — Chapter 2 Cond-Step:
    Same insight-level storage as StrategyInsightMemory, but with
    step-level retrieval: every N action steps during an episode,
    the agent generates a new query from its current trajectory
    and re-retrieves insights to replace the ones in context.

    - Store: identical to StrategyInsightMemory
    - Retrieve: identical to StrategyInsightMemory
    - Step re-query: generate_step_query() builds a new query
      from the recent trajectory via a lightweight LLM call.
    """

    STEP_QUERY_PROMPT = (
        "You are observing an agent's ongoing task execution. "
        "Based on the trajectory so far, generate a SHORT retrieval query "
        "(1-2 sentences) that would help find past experience relevant to "
        "the agent's CURRENT task, situation and challenges.\n\n"
        "Trajectory (recent steps):\n{trajectory}\n\n"
        "Please generate a retrieval query in the following format:\n"
        "<query>...</query>"
    )

    def __init__(
        self,
        reme_base_url: str = "http://localhost:8123/",
        reme_workspace_id: str = "task_workspace",
        success_only: bool = True,
        k_retrieval: int = 3,
        store_flow_name: str | None = None,
        step_retrieval_interval: int = 4,
    ):
        super().__init__(
            reme_base_url=reme_base_url,
            reme_workspace_id=reme_workspace_id,
            success_only=success_only,
            k_retrieval=k_retrieval,
            store_flow_name=store_flow_name,
        )
        self.type = "strategy_insight_step"
        self.step_retrieval = True
        self.step_retrieval_interval = step_retrieval_interval

    def _summarize_recent_trajectory(self, conversation: list) -> str:
        """Extract the most recent turns from conversation for query generation."""
        recent = []
        for msg in conversation:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))
            else:
                role = getattr(msg, "role", getattr(msg, "from", ""))
                content = getattr(msg, "content", getattr(msg, "value", ""))
            if "Below are some experiences that may be relevant" in content:
                continue
            label = "Action" if role in ("assistant", "gpt") else "Observation"
            truncated = content[:500] if len(content) > 500 else content
            recent.append(f"[{label}]: {truncated}")
        return "\n".join(recent)

    def generate_step_query(self, agent, conversation: list) -> str | None:
        """
        Generate a retrieval query from the current trajectory using the
        same APIAgent. Returns None if generation fails.
        """
        from . import APIAgent as _APIAgent

        if not isinstance(agent, _APIAgent):
            return None

        trajectory_summary = self._summarize_recent_trajectory(conversation)
        if not trajectory_summary.strip():
            return None

        prompt_text = self.STEP_QUERY_PROMPT.format(trajectory=trajectory_summary)

        from .types import APIConversationMessage
        query_conversation = [
            APIConversationMessage({
                "role": "user",
                "content": prompt_text,
                "reasoning_content": None,
            })
        ]

        try:
            generated_text, _ = agent.generate(query_conversation, temperature=0.3)
            step_query = generated_text.strip()
            if ("<query>" in generated_text) and ("</query>" in generated_text):
                step_query = generated_text.split("<query>")[1].split("</query>")[0].strip()
            if step_query:
                print(f"[StepRetrieval] Generated step query: {step_query}")
                return step_query
        except Exception as e:
            print(f"[StepRetrieval] Failed to generate step query: {e}")

        return None


MEMORY_CLS_MAP = {
    "raw": RawMemory,
    "strategy": StrategyMemory,
    "strategy_rewrite": StrategyRewriteMemory,
    "strategy_insight": StrategyInsightMemory,
    "strategy_insight_step": StrategyInsightStepMemory,
    "hybrid_traj_insight": HybridTrajInsightMemory,
    "null": NullMemory,
}