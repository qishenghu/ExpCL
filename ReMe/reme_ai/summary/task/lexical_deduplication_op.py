"""Lexical/BM25-friendly deduplication for task memories (no dense embeddings).

Why this exists:
- The existing `MemoryDeduplicationOp` relies on `embedding_model`, which is not
  available for BM25 vector stores.
- For BM25-based experiments, we still want to remove duplicates to reduce
  effective noise (retrieval dilution), especially for Strategy/Insight memories.

Approach:
- Use BM25 (vector_store.search) to retrieve candidate existing memories using
  the new memory's `when_to_use` as the query (lexical recall).
- Compute token-set Jaccard similarity on `(when_to_use + content)` between the
  new memory and each candidate.
- If similarity >= threshold, treat as duplicate. Keep the newer memory (by
  `time_modified` / `time_created`) and mark older ones for deletion.

This op writes:
- `response.metadata["deleted_memory_ids"]`: memory_ids to delete
- `response.metadata["memory_list"]`: memories to insert (deduplicated)
"""

from __future__ import annotations

import datetime
import re
from typing import Any, AbstractSet, List, Set

from flowllm.core.context import C  # type: ignore[import-not-found]
from flowllm.core.op import BaseAsyncOp  # type: ignore[import-not-found]
from loguru import logger  # type: ignore[import-not-found]

from reme_ai.schema.memory import BaseMemory, vector_node_to_memory


_TOKEN_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+", re.UNICODE)


def _tokenize_regex(text: str, max_tokens: int | None = None) -> Set[str]:
    if not text:
        return set()
    tokens = _TOKEN_RE.findall(text.lower())
    if max_tokens is not None and max_tokens > 0:
        tokens = tokens[:max_tokens]
    return set(tokens)


def _tokenize_tiktoken(text: str, encoding_name: str, max_tokens: int | None = None) -> Set[int]:
    if not text:
        return set()
    try:
        import tiktoken  # type: ignore
    except Exception as e:
        raise RuntimeError(f"tiktoken is not available, cannot use tokenizer=tiktoken: {e}")
    enc = tiktoken.get_encoding(encoding_name)
    ids = enc.encode(text)
    if max_tokens is not None and max_tokens > 0:
        ids = ids[:max_tokens]
    return set(ids)


def _jaccard(a: AbstractSet[Any], b: AbstractSet[Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _parse_time(s: str) -> datetime.datetime | None:
    if not s:
        return None
    # ReMe uses "%Y-%m-%d %H:%M:%S"
    try:
        return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def _memory_newer(a: BaseMemory, b: BaseMemory) -> bool:
    """Return True if memory a is newer than memory b."""
    ta = _parse_time(getattr(a, "time_modified", "")) or _parse_time(getattr(a, "time_created", ""))
    tb = _parse_time(getattr(b, "time_modified", "")) or _parse_time(getattr(b, "time_created", ""))
    if ta and tb:
        return ta >= tb
    if ta and not tb:
        return True
    if not ta and tb:
        return False
    # Fall back: treat a as newer (write-time memories are typically newest)
    return True


@C.register_op()
class LexicalDeduplicationOp(BaseAsyncOp):
    """Deduplicate task memories using lexical similarity (BM25-friendly)."""

    file_path: str = __file__

    async def async_execute(self):
        workspace_id: str = self.context.get("workspace_id") or self.context.workspace_id
        new_memories: List[BaseMemory] = self.context.response.metadata.get("memory_list", [])
        if not new_memories:
            logger.info("No memories found for lexical deduplication")
            return

        similarity_threshold: float = float(self.op_params.get("similarity_threshold", 0.9))
        candidate_top_k: int = int(self.op_params.get("candidate_top_k", 10))
        max_tokens: int | None = self.op_params.get("max_tokens", 512)
        if max_tokens is not None:
            max_tokens = int(max_tokens)
        tokenizer: str = str(self.op_params.get("tokenizer", "tiktoken"))
        tiktoken_encoding: str = str(self.op_params.get("tiktoken_encoding", "cl100k_base"))

        deleted_memory_ids: List[str] = []
        kept_new_memories: List[BaseMemory] = []

        for mem in new_memories:
            # Build lexical signature
            mem_text = f"{mem.when_to_use}\n{mem.content}"
            if tokenizer == "tiktoken":
                mem_tokens = _tokenize_tiktoken(mem_text, encoding_name=tiktoken_encoding, max_tokens=max_tokens)
            else:
                mem_tokens = _tokenize_regex(mem_text, max_tokens=max_tokens)

            # Candidate retrieval: use when_to_use (BM25 index key) to get nearby memories
            query = (mem.when_to_use or "").strip()
            candidates = []
            if query and hasattr(self, "vector_store") and self.vector_store and workspace_id:
                try:
                    nodes = await self.vector_store.async_search(
                        query=query,
                        workspace_id=workspace_id,
                        top_k=candidate_top_k,
                    )
                    candidates = [vector_node_to_memory(n) for n in nodes]
                except Exception as e:
                    logger.warning(f"LexicalDeduplicationOp: candidate search failed: {e}")

            duplicates: List[BaseMemory] = []
            for cand in candidates:
                if getattr(cand, "memory_id", None) == getattr(mem, "memory_id", None):
                    continue
                cand_text = f"{cand.when_to_use}\n{cand.content}"
                if tokenizer == "tiktoken":
                    cand_tokens = _tokenize_tiktoken(cand_text, encoding_name=tiktoken_encoding, max_tokens=max_tokens)
                else:
                    cand_tokens = _tokenize_regex(cand_text, max_tokens=max_tokens)
                sim = _jaccard(mem_tokens, cand_tokens)
                if sim >= similarity_threshold:
                    duplicates.append(cand)

            if not duplicates:
                kept_new_memories.append(mem)
                continue

            # Resolve duplicates: keep the newest between mem and all duplicates
            keep_new = True
            for dup in duplicates:
                if not _memory_newer(mem, dup):
                    keep_new = False
                    break

            if keep_new:
                # Delete all older duplicates in store, keep new mem
                for dup in duplicates:
                    deleted_memory_ids.append(dup.memory_id)
                kept_new_memories.append(mem)
            else:
                # Drop new mem (keep existing). Do not delete anything.
                logger.info(
                    f"LexicalDeduplicationOp: dropped new memory due to newer/equal existing duplicate(s), "
                    f"when_to_use='{(mem.when_to_use or '')[:60]}...'"
                )

        # De-duplicate deletion list
        deleted_memory_ids = list(dict.fromkeys(deleted_memory_ids))

        # Merge with any previous deletions prepared by earlier ops in the flow
        prev_deleted = self.context.response.metadata.get("deleted_memory_ids", [])
        if prev_deleted:
            deleted_memory_ids = list(dict.fromkeys([*prev_deleted, *deleted_memory_ids]))

        self.context.response.metadata["deleted_memory_ids"] = deleted_memory_ids
        self.context.response.metadata["memory_list"] = kept_new_memories
        logger.info(
            f"LexicalDeduplicationOp: input={len(new_memories)}, kept={len(kept_new_memories)}, deleted_existing={len(deleted_memory_ids)}"
        )

