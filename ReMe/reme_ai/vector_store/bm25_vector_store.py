"""BM25 VectorStore implementation using Lucene via pyserini.

This module provides a BM25-based vector store that uses Apache Lucene for
indexing and searching. Unlike semantic vector stores, BM25 performs lexical
matching which is useful for experiments studying retrieval dilution effects.

Key features:
- Native incremental indexing (no need to rebuild entire index)
- BM25 parameters (k1, b) are configurable
- Compatible with ReMe framework's VectorStore interface
- Uses pyserini for Lucene integration

Usage:
    store = Bm25VectorStore(store_dir="./bm25_index", bm25_k1=1.2, bm25_b=0.75)
    store.insert(nodes, workspace_id="my_workspace")
    results = store.search("query text", workspace_id="my_workspace", top_k=5)
"""

import json
import os
import shutil
from pathlib import Path
from typing import List, Iterable, Dict, Any, Optional

from flowllm.core.context import C
from flowllm.core.schema import VectorNode
from flowllm.core.vector_store.base_vector_store import BaseVectorStore
from loguru import logger

# Lazy import pyserini components to avoid JVM initialization issues
_LUCENE_CLASSES = None


def _get_lucene_classes():
    """Lazy initialization of Lucene classes via pyserini."""
    global _LUCENE_CLASSES
    if _LUCENE_CLASSES is None:
        from pyserini.pyclass import autoclass
        
        _LUCENE_CLASSES = {
            'Constants': autoclass('io.anserini.index.Constants'),
            'Path': autoclass('java.nio.file.Paths'),
            'FSDirectory': autoclass('org.apache.lucene.store.FSDirectory'),
            'StandardAnalyzer': autoclass('org.apache.lucene.analysis.standard.StandardAnalyzer'),
            'IndexWriterConfig': autoclass('org.apache.lucene.index.IndexWriterConfig'),
            'OpenMode': autoclass('org.apache.lucene.index.IndexWriterConfig$OpenMode'),
            'IndexWriter': autoclass('org.apache.lucene.index.IndexWriter'),
            'Term': autoclass('org.apache.lucene.index.Term'),
            'TermQuery': autoclass('org.apache.lucene.search.TermQuery'),
            'Document': autoclass('org.apache.lucene.document.Document'),
            'TextField': autoclass('org.apache.lucene.document.TextField'),
            'StringField': autoclass('org.apache.lucene.document.StringField'),
            'BinaryDocValuesField': autoclass('org.apache.lucene.document.BinaryDocValuesField'),
            'StoredField': autoclass('org.apache.lucene.document.StoredField'),
            'FieldStore': autoclass('org.apache.lucene.document.Field$Store'),
            'BytesRef': autoclass('org.apache.lucene.util.BytesRef'),
        }
    return _LUCENE_CLASSES


@C.register_vector_store("bm25")
class Bm25VectorStore(BaseVectorStore):
    """BM25-based vector store using Apache Lucene.
    
    This implementation uses pyserini to interface with Lucene for BM25
    lexical search. It supports incremental indexing and is designed for
    experiments studying retrieval dilution effects.
    
    Attributes:
        store_dir: Directory path for Lucene index storage.
        bm25_k1: BM25 k1 parameter (term frequency saturation). Default: 1.2
        bm25_b: BM25 b parameter (document length normalization). Default: 0.75
    
    Note:
        This store does NOT use embedding models. It performs pure lexical
        matching using the BM25 algorithm.
    """
    
    def __init__(
        self,
        store_dir: str = "./bm25_vector_store",
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        **kwargs,
    ):
        """Initialize BM25 VectorStore.
        
        Args:
            store_dir: Directory path for Lucene index storage.
            bm25_k1: BM25 k1 parameter (default: 1.2).
            bm25_b: BM25 b parameter (default: 0.75).
            **kwargs: Additional arguments passed to BaseVectorStore.
        """
        # BM25 store does not need embedding model
        # Remove embedding_model from kwargs if passed by framework
        kwargs.pop('embedding_model', None)
        super().__init__(embedding_model=None, **kwargs)
        
        self.store_dir = store_dir
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        
        # Create store directory
        Path(self.store_dir).mkdir(parents=True, exist_ok=True)
        
        # Cache for LuceneSearcher instances
        self._searchers: Dict[str, Any] = {}
        
        logger.info(f"Bm25VectorStore initialized: store_dir={store_dir}, k1={bm25_k1}, b={bm25_b}")
    
    def _get_index_path(self, workspace_id: str) -> str:
        """Get the Lucene index directory path for a workspace."""
        return os.path.join(self.store_dir, workspace_id)
    
    def _get_writer(self, workspace_id: str, create: bool = False):
        """Get an IndexWriter for the workspace.
        
        Args:
            workspace_id: Workspace identifier.
            create: If True, create new index. If False, append to existing.
            
        Returns:
            Lucene IndexWriter instance.
        """
        lc = _get_lucene_classes()
        
        index_path = self._get_index_path(workspace_id)
        Path(index_path).mkdir(parents=True, exist_ok=True)
        
        directory = lc['FSDirectory'].open(lc['Path'].get(index_path))
        config = lc['IndexWriterConfig'](lc['StandardAnalyzer']())
        
        if create:
            config.setOpenMode(lc['OpenMode'].CREATE)
        else:
            # Use CREATE_OR_APPEND to handle both new and existing indices
            config.setOpenMode(lc['OpenMode'].CREATE_OR_APPEND)
        
        return lc['IndexWriter'](directory, config)
    
    def _add_document(self, writer, node: VectorNode):
        """Add a single VectorNode to the index.
        
        Args:
            writer: Lucene IndexWriter instance.
            node: VectorNode to add.
        """
        lc = _get_lucene_classes()
        
        doc = lc['Document']()
        
        # ID field (StringField + BinaryDocValuesField for pyserini compatibility)
        doc.add(lc['StringField'](
            lc['Constants'].ID, 
            node.unique_id, 
            lc['FieldStore'].YES
        ))
        doc.add(lc['BinaryDocValuesField'](
            lc['Constants'].ID,
            lc['BytesRef'](node.unique_id.encode('utf-8'))
        ))
        
        # Content field for BM25 search
        doc.add(lc['TextField'](
            lc['Constants'].CONTENTS,
            node.content,
            lc['FieldStore'].NO
        ))
        
        # Raw field to store full node data as JSON
        raw_data = {
            'unique_id': node.unique_id,
            'content': node.content,
            'workspace_id': node.workspace_id,
            'metadata': node.metadata,
        }
        doc.add(lc['StoredField'](
            lc['Constants'].RAW,
            json.dumps(raw_data, ensure_ascii=False)
        ))
        
        writer.addDocument(doc)
    
    def _get_searcher(self, workspace_id: str):
        """Get or create a LuceneSearcher for the workspace.
        
        Args:
            workspace_id: Workspace identifier.
            
        Returns:
            LuceneSearcher instance configured with BM25.
        """
        from pyserini.search.lucene import LuceneSearcher
        
        index_path = self._get_index_path(workspace_id)
        
        if workspace_id not in self._searchers:
            if not os.path.exists(index_path):
                return None
            
            searcher = LuceneSearcher(index_path)
            searcher.set_bm25(k1=self.bm25_k1, b=self.bm25_b)
            self._searchers[workspace_id] = searcher
        
        return self._searchers[workspace_id]
    
    def _refresh_searcher(self, workspace_id: str):
        """Refresh the searcher to see newly indexed documents."""
        if workspace_id in self._searchers:
            try:
                self._searchers[workspace_id].close()
            except Exception:
                pass
            del self._searchers[workspace_id]
    
    def _node_from_hit(self, searcher, hit) -> VectorNode:
        """Convert a search hit to VectorNode.
        
        Args:
            searcher: LuceneSearcher instance.
            hit: Search hit object.
            
        Returns:
            VectorNode reconstructed from the hit.
        """
        raw_json = searcher.doc(hit.docid).raw()
        raw_data = json.loads(raw_json)
        
        node = VectorNode(
            unique_id=raw_data.get('unique_id', hit.docid),
            content=raw_data.get('content', ''),
            workspace_id=raw_data.get('workspace_id', ''),
            metadata=raw_data.get('metadata', {}),
        )
        # Add BM25 score to metadata
        node.metadata['score'] = hit.score
        
        return node
    
    # ==================== BaseVectorStore Interface ====================
    
    def exist_workspace(self, workspace_id: str, **kwargs) -> bool:
        """Check if a workspace exists."""
        index_path = self._get_index_path(workspace_id)
        return os.path.exists(index_path) and os.path.isdir(index_path)
    
    def create_workspace(self, workspace_id: str, **kwargs):
        """Create a new workspace (empty Lucene index)."""
        if self.exist_workspace(workspace_id):
            logger.warning(f"Workspace {workspace_id} already exists")
            return
        
        # Create empty index
        writer = self._get_writer(workspace_id, create=True)
        writer.commit()
        writer.close()
        
        logger.info(f"Created BM25 workspace: {workspace_id}")
    
    def delete_workspace(self, workspace_id: str, **kwargs):
        """Delete a workspace and all its data."""
        # Close searcher if open
        self._refresh_searcher(workspace_id)
        
        index_path = self._get_index_path(workspace_id)
        if os.path.exists(index_path):
            shutil.rmtree(index_path)
            logger.info(f"Deleted BM25 workspace: {workspace_id}")
    
    def list_workspace(self, **kwargs) -> List[str]:
        """List all existing workspaces."""
        workspaces = []
        if os.path.exists(self.store_dir):
            for name in os.listdir(self.store_dir):
                path = os.path.join(self.store_dir, name)
                if os.path.isdir(path):
                    workspaces.append(name)
        return workspaces
    
    def search(
        self,
        query: str,
        workspace_id: str,
        top_k: int = 1,
        filter_dict: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[VectorNode]:
        """Search for documents using BM25.
        
        Args:
            query: Query text.
            workspace_id: Workspace to search in.
            top_k: Number of results to return.
            filter_dict: Metadata filters (not implemented yet).
            
        Returns:
            List of VectorNode objects sorted by BM25 score (descending).
        """
        if not self.exist_workspace(workspace_id):
            logger.warning(f"Workspace {workspace_id} does not exist")
            return []
        
        searcher = self._get_searcher(workspace_id)
        if searcher is None:
            return []
        
        try:
            hits = searcher.search(query, k=top_k)
        except Exception as e:
            logger.error(f"BM25 search error: {e}")
            return []
        
        nodes = []
        for hit in hits:
            try:
                node = self._node_from_hit(searcher, hit)
                nodes.append(node)
            except Exception as e:
                logger.error(f"Error parsing hit {hit.docid}: {e}")
        
        logger.debug(f"BM25 search: query='{query[:50]}...', found={len(nodes)}")
        return nodes
    
    def insert(
        self,
        nodes: VectorNode | List[VectorNode],
        workspace_id: str,
        **kwargs,
    ):
        """Insert nodes into the workspace.
        
        Args:
            nodes: Single node or list of nodes to insert.
            workspace_id: Target workspace.
        """
        if isinstance(nodes, VectorNode):
            nodes = [nodes]
        
        if not nodes:
            return
        
        # Get writer (create or append)
        writer = self._get_writer(workspace_id, create=False)
        
        for node in nodes:
            node.workspace_id = workspace_id
            self._add_document(writer, node)
        
        writer.commit()
        writer.close()
        
        # Refresh searcher to see new documents
        self._refresh_searcher(workspace_id)
        
        logger.debug(f"Inserted {len(nodes)} nodes into BM25 workspace {workspace_id}")
    
    def delete(
        self,
        node_ids: str | List[str],
        workspace_id: str,
        **kwargs,
    ):
        """Delete nodes from the workspace.
        
        Args:
            node_ids: Single node ID or list of IDs to delete.
            workspace_id: Target workspace.
        """
        if isinstance(node_ids, str):
            node_ids = [node_ids]
        
        if not node_ids:
            return
        
        if not self.exist_workspace(workspace_id):
            logger.warning(f"Workspace {workspace_id} does not exist")
            return
        
        lc = _get_lucene_classes()
        
        writer = self._get_writer(workspace_id, create=False)
        
        for node_id in node_ids:
            term = lc['Term'](lc['Constants'].ID, node_id)
            query = lc['TermQuery'](term)
            writer.deleteDocuments(query)
        
        writer.commit()
        writer.close()
        
        # Refresh searcher
        self._refresh_searcher(workspace_id)
        
        logger.debug(f"Deleted {len(node_ids)} nodes from BM25 workspace {workspace_id}")
    
    def iter_workspace_nodes(
        self,
        workspace_id: str,
        **kwargs,
    ) -> Iterable[VectorNode]:
        """Iterate over all nodes in a workspace.
        
        Args:
            workspace_id: Workspace to iterate.
            
        Yields:
            VectorNode objects from the workspace.
        """
        if not self.exist_workspace(workspace_id):
            return
        
        lc = _get_lucene_classes()
        index_path = self._get_index_path(workspace_id)
        
        try:
            # Use DirectoryReader to iterate all documents
            from pyserini.pyclass import autoclass
            DirectoryReader = autoclass('org.apache.lucene.index.DirectoryReader')
            
            directory = lc['FSDirectory'].open(lc['Path'].get(index_path))
            reader = DirectoryReader.open(directory)
            
            num_docs = reader.numDocs()
            logger.debug(f"Iterating {num_docs} documents in workspace {workspace_id}")
            
            for i in range(reader.maxDoc()):
                # Skip deleted documents
                if reader.hasDeletions():
                    # Check if this doc is deleted by trying to get it
                    try:
                        doc = reader.storedFields().document(i)
                    except Exception:
                        continue
                else:
                    doc = reader.storedFields().document(i)
                
                if doc is None:
                    continue
                
                # Extract fields
                doc_id = doc.get(lc['Constants'].ID)
                raw_json = doc.get(lc['Constants'].RAW)
                
                if not raw_json:
                    continue
                
                try:
                    raw_data = json.loads(raw_json)
                    node = VectorNode(
                        unique_id=raw_data.get('unique_id', doc_id or ''),
                        content=raw_data.get('content', ''),
                        workspace_id=raw_data.get('workspace_id', workspace_id),
                        metadata=raw_data.get('metadata', {}),
                    )
                    yield node
                except Exception as e:
                    logger.error(f"Error parsing document {i}: {e}")
                    
            reader.close()
            directory.close()
            
        except Exception as e:
            logger.error(f"Error iterating workspace {workspace_id}: {e}")
            import traceback
            traceback.print_exc()
    
    def copy_workspace(
        self,
        src_workspace_id: str,
        dest_workspace_id: str,
        **kwargs,
    ):
        """Copy one workspace to another.
        
        Args:
            src_workspace_id: Source workspace.
            dest_workspace_id: Destination workspace.
        """
        if not self.exist_workspace(src_workspace_id):
            logger.warning(f"Source workspace {src_workspace_id} does not exist")
            return
        
        # Close any open searchers
        self._refresh_searcher(src_workspace_id)
        self._refresh_searcher(dest_workspace_id)
        
        src_path = self._get_index_path(src_workspace_id)
        dest_path = self._get_index_path(dest_workspace_id)
        
        # Remove destination if exists
        if os.path.exists(dest_path):
            shutil.rmtree(dest_path)
        
        # Copy directory
        shutil.copytree(src_path, dest_path)
        
        logger.info(f"Copied BM25 workspace {src_workspace_id} to {dest_workspace_id}")
    
    def dump_workspace(
        self,
        workspace_id: str,
        path: str | Path = "",
        callback_fn=None,
        **kwargs,
    ):
        """Export workspace data to a file.
        
        Args:
            workspace_id: Workspace to export.
            path: Output file path.
            callback_fn: Optional callback for node transformation.
        """
        if not path:
            path = f"{workspace_id}_bm25_dump.jsonl"
        
        path = Path(path)
        
        with open(path, 'w', encoding='utf-8') as f:
            for node in self.iter_workspace_nodes(workspace_id):
                data = {
                    'unique_id': node.unique_id,
                    'content': node.content,
                    'workspace_id': node.workspace_id,
                    'metadata': node.metadata,
                }
                if callback_fn:
                    data = callback_fn(data)
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        
        logger.info(f"Dumped BM25 workspace {workspace_id} to {path}")
    
    def load_workspace(
        self,
        workspace_id: str,
        path: str | Path = "",
        nodes: Optional[List[VectorNode]] = None,
        callback_fn=None,
        **kwargs,
    ):
        """Import data into a workspace.
        
        Args:
            workspace_id: Target workspace.
            path: Input file path (JSONL format).
            nodes: Alternative: list of nodes to load.
            callback_fn: Optional callback for transforming dict to VectorNode.
                        If provided, should accept dict and return VectorNode.
        """
        if nodes:
            self.insert(nodes, workspace_id)
            return
        
        if not path:
            logger.warning("No path or nodes provided for load_workspace")
            return
        
        path = Path(path)
        if not path.exists():
            logger.warning(f"File {path} does not exist")
            return
        
        nodes_to_insert = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line.strip())
                    if callback_fn:
                        # callback_fn transforms dict -> VectorNode
                        result = callback_fn(data)
                        if isinstance(result, VectorNode):
                            node = result
                        else:
                            # If callback returns dict, create VectorNode from it
                            node = VectorNode(
                                unique_id=result.get('unique_id', ''),
                                content=result.get('content', ''),
                                workspace_id=workspace_id,
                                metadata=result.get('metadata', {}),
                            )
                    else:
                        # No callback, create VectorNode from raw dict
                        node = VectorNode(
                            unique_id=data.get('unique_id', ''),
                            content=data.get('content', ''),
                            workspace_id=workspace_id,
                            metadata=data.get('metadata', {}),
                        )
                    nodes_to_insert.append(node)
        
        if nodes_to_insert:
            self.insert(nodes_to_insert, workspace_id)
        
        logger.info(f"Loaded {len(nodes_to_insert)} nodes into BM25 workspace {workspace_id}")
    
    def close(self):
        """Close all open searchers."""
        for workspace_id in list(self._searchers.keys()):
            try:
                self._searchers[workspace_id].close()
            except Exception:
                pass
        self._searchers.clear()
        logger.info("Closed Bm25VectorStore")
