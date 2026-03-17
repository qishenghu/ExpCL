"""Embedding-based deduplication op for BM25 experiments (online).

Motivation:
- BM25 vector store does not provide dense embeddings, so the existing
  `MemoryDeduplicationOp` (which depends on `vector_store.embedding_model`)
  cannot be used.
- For RQ2 online update, we want embedding-based near-dup detection for
  Strategy/Raw/Hybrid memories while still using BM25 for retrieval.

How it works:
- For each new memory to insert:
  - BM25-recall candidate existing memories using `when_to_use` as query
  - Compute embeddings via OpenAI-compatible `/embeddings` API
  - Cosine similarity (L2-normalized dot product)
  - If sim >= tau, delete the older candidate(s) and keep the new memory
- Also deduplicate within the current batch to avoid inserting near-duplicates
  created in the same request.

Outputs (compatible with UpdateVectorStoreOp):
- response.metadata["deleted_memory_ids"]: list[str]
- response.metadata["memory_list"]: list[BaseMemory]  (kept new memories)
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from flowllm.core.context import C  # type: ignore[import-not-found]
from flowllm.core.op import BaseAsyncOp  # type: ignore[import-not-found]
from loguru import logger  # type: ignore[import-not-found]

from reme_ai.schema.memory import BaseMemory, vector_node_to_memory


def _truncate_by_tiktoken(text: str, encoding: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    try:
        import tiktoken  # type: ignore
    except Exception:
        return text
    enc = tiktoken.get_encoding(encoding)
    ids = enc.encode(text)
    if len(ids) <= max_tokens:
        return text
    return enc.decode(ids[:max_tokens])


def _l2_normalize(mat):
    import numpy as np  # type: ignore

    x = np.asarray(mat, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def _cosine(a, b) -> float:
    import numpy as np  # type: ignore

    return float(np.dot(a, b))


def _openai_compatible_embeddings(
    *,
    base_url: str,
    api_key: str,
    model: str,
    inputs: List[str],
    timeout: int,
) -> List[List[float]]:
    import requests  # type: ignore

    url = base_url.rstrip("/") + "/embeddings"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": model, "input": inputs}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"embeddings API failed: status={resp.status_code}, text={resp.text[:500]}")
    data = resp.json()
    return [row["embedding"] for row in data.get("data", [])]


async def _embed_async(
    *,
    base_url: str,
    api_key: str,
    model: str,
    inputs: List[str],
    timeout: int,
    batch_size: int,
    sleep_s: float,
    max_retries: int,
) -> List[List[float]]:
    """Call embeddings API with small batches (DashScope: <=10)."""
    bs = min(int(batch_size), 10)
    out: List[List[float]] = []
    for start in range(0, len(inputs), bs):
        batch = inputs[start : start + bs]
        last_err: Optional[Exception] = None
        for attempt in range(int(max_retries)):
            try:
                got = await asyncio.to_thread(
                    _openai_compatible_embeddings,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    inputs=batch,
                    timeout=timeout,
                )
                if len(got) != len(batch):
                    raise RuntimeError(f"embedding batch mismatch: got={len(got)} want={len(batch)}")
                out.extend(got)
                last_err = None
                break
            except Exception as e:
                last_err = e
                await asyncio.sleep(min(10.0, 0.8 * (2**attempt)))
        if last_err is not None:
            raise last_err
        if sleep_s > 0:
            await asyncio.sleep(float(sleep_s))
    return out


def _build_text(mem: BaseMemory, view: str) -> str:
    # In ReMe schema, the content field is already the "memory text" for TaskMemory,
    # RawTrajectoryMemory, and Hybrid stored as RawTrajectoryMemory.
    if view in ("strategy", "raw", "hybrid"):
        return (mem.content or "").strip() if isinstance(mem.content, str) else str(mem.content)
    raise ValueError(f"Unknown view={view}")


@C.register_op()
class EmbeddingDeduplicationOp(BaseAsyncOp):
    """Embedding-based online deduplication for task memories."""

    file_path: str = __file__

    async def async_execute(self):
        workspace_id: str = self.context.get("workspace_id") or self.context.workspace_id
        new_memories: List[BaseMemory] = self.context.response.metadata.get("memory_list", [])
        if not new_memories:
            logger.info("EmbeddingDeduplicationOp: no memory_list")
            return

        # Params
        view: str = str(self.op_params.get("view", "strategy"))
        tau: float = float(self.op_params.get("tau", 0.9))
        candidate_top_k: int = int(self.op_params.get("candidate_top_k", 20))
        model: str = str(self.op_params.get("model", "text-embedding-v4"))
        encoding: str = str(self.op_params.get("encoding", "cl100k_base"))
        max_tokens: int = int(self.op_params.get("max_tokens", 2048))
        timeout: int = int(self.op_params.get("timeout", 120))
        batch_size: int = int(self.op_params.get("batch_size", 10))
        sleep_s: float = float(self.op_params.get("sleep", 0.0))
        max_retries: int = int(self.op_params.get("max_retries", 6))

        # Prefer ReMe-process embedding envs; fallback to common OPENAI_* envs.
        base_url = (os.environ.get("FLOW_EMBEDDING_BASE_URL") or os.environ.get("OPENAI_API_BASE") or "").strip()
        api_key = (os.environ.get("FLOW_EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not base_url or not api_key:
            raise RuntimeError(
                "EmbeddingDeduplicationOp requires FLOW_EMBEDDING_BASE_URL/FLOW_EMBEDDING_API_KEY "
                "(or OPENAI_API_BASE/OPENAI_API_KEY) in ReMe service env."
            )

        deleted_ids: List[str] = []
        kept: List[BaseMemory] = []
        kept_vecs = []  # normalized vectors for within-batch dedup

        for mem in new_memories:
            query = (mem.when_to_use or "").strip()
            if not query:
                kept.append(mem)
                continue

            # candidate recall (BM25)
            candidates: List[BaseMemory] = []
            try:
                nodes = await self.vector_store.async_search(query=query, workspace_id=workspace_id, top_k=candidate_top_k)
                candidates = [vector_node_to_memory(n) for n in nodes]
            except Exception as e:
                logger.warning(f"EmbeddingDeduplicationOp: candidate search failed: {e}")

            # Build texts: new + candidates
            new_text = _truncate_by_tiktoken(_build_text(mem, view), encoding=encoding, max_tokens=max_tokens)
            cand_texts = [
                _truncate_by_tiktoken(_build_text(c, view), encoding=encoding, max_tokens=max_tokens) for c in candidates
            ]
            texts = [new_text, *cand_texts]

            # Compute embeddings (one API call series)
            embs = await _embed_async(
                base_url=base_url,
                api_key=api_key,
                model=model,
                inputs=texts,
                timeout=timeout,
                batch_size=batch_size,
                sleep_s=sleep_s,
                max_retries=max_retries,
            )
            vecs = _l2_normalize(embs)
            v_new = vecs[0]

            # Within-batch dedup: if new is too similar to an already kept new mem, drop it
            if kept_vecs:
                max_sim_new = max(_cosine(v_new, v) for v in kept_vecs)
                if max_sim_new >= tau:
                    continue

            # Compare to existing candidates; delete older ones if too similar
            for cand, v_c in zip(candidates, vecs[1:], strict=False):
                if not getattr(cand, "memory_id", None):
                    continue
                if cand.memory_id == mem.memory_id:
                    continue
                sim = _cosine(v_new, v_c)
                if sim >= tau:
                    deleted_ids.append(cand.memory_id)

            kept.append(mem)
            kept_vecs.append(v_new)

        # merge with previous deletions
        prev_deleted = self.context.response.metadata.get("deleted_memory_ids", [])
        merged = [*prev_deleted, *deleted_ids] if prev_deleted else deleted_ids
        # de-dup preserve order
        merged = list(dict.fromkeys(merged))

        self.context.response.metadata["deleted_memory_ids"] = merged
        self.context.response.metadata["memory_list"] = kept
        logger.info(
            f"EmbeddingDeduplicationOp(view={view}, tau={tau}): input={len(new_memories)}, kept={len(kept)}, deleted_existing={len(merged)}"
        )

