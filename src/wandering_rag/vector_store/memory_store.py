"""In-memory vector store for testing without Qdrant."""
import logging
from typing import List, Optional
import qdrant_client.conversions.common_types as types
from wandering_rag.vector_store.vector_doc import VectorDoc

logger = logging.getLogger(__name__)

class MemoryStore:
    """An in-memory vector store implementation for testing."""
    
    def __init__(self, vector_size: int, collection_name: str = "wandering-rag-docs"):
        """
        Initialize the MemoryStore.
        
        Args:
            collection_name: Name of the collection to use
            vector_size: Dimensionality of vectors to store
        """
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.vectors = {}  # id -> (vector, payload)
        self.logger = logging.getLogger(__name__)
    
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Clean up resources."""
        logger.info("Memory store closed")
    
    def ensure_collection_exists(self) -> None:
        """Ensure that the collection exists (no-op for memory store)."""
        pass
    
    def ensure_payload_indexes_exist(self) -> None:
        """Ensure that the required payload indexes exist (no-op for memory store)."""
        pass

    def add_vectors(self, docs: List[VectorDoc]) -> None:
        """
        Add vectors to the collection.
        
        Args:
            docs: List of VectorDoc objects to add
        """
        for doc in docs:
            point_id = str(doc.id)
            payload = doc.payload.to_dict()
            self.vectors[point_id] = (doc.vector, payload)
    
    def find_point_by_chunk(self, doc_id: str, chunk_index: int):
        """Find a point by doc_id and chunk_index."""
        for point_id, (vector, payload) in self.vectors.items():
            if payload.get("doc_id") == doc_id and payload.get("chunk_index") == chunk_index:
                return self._create_record(point_id, vector, payload)
        return None
    
    def _create_record(self, id, vector, payload):
        """Create a record object compatible with Qdrant."""
        class Record:
            def __init__(self, id, vector, payload):
                self.id = id
                self.vector = vector
                self.payload = payload
                self.score = 1.0
        return Record(id, vector, payload)
    
    def search(self, query_vector: List[float], limit: int = 10, threshold: float = 0.6, filter: Optional[types.Filter] = None) -> List[VectorDoc]:
        """
        Search for similar vectors (simple cosine similarity).
        
        Args:
            query_vector: The query vector
            limit: Maximum number of results to return
            threshold: Minimum similarity score threshold
            filter: Optional filter condition (not implemented for memory store)
        
        Returns:
            List of VectorDoc objects
        """
        import numpy as np
        
        results = []
        for point_id, (vector, payload) in self.vectors.items():
            # Simple cosine similarity
            query_np = np.array(query_vector)
            vector_np = np.array(vector)
            
            # Normalize vectors
            query_norm = query_np / (np.linalg.norm(query_np) + 1e-8)
            vector_norm = vector_np / (np.linalg.norm(vector_np) + 1e-8)
            
            similarity = np.dot(query_norm, vector_norm)
            
            if similarity >= threshold:
                results.append(VectorDoc.from_vector_point(
                    id=point_id,
                    vector=vector,
                    score=similarity,
                    payload_dict=payload
                ))
        
        # Sort by score and limit
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]
    
    def scroll(self, limit: int = 10, filter: Optional[types.Filter] = None) -> List[VectorDoc]:
        """
        Scroll through the collection.
        
        Args:
            limit: Maximum number of results to return
            filter: Optional filter condition (not implemented for memory store)
        """
        results = []
        for point_id, (vector, payload) in self.vectors.items():
            results.append(VectorDoc.from_vector_point(
                id=point_id,
                payload_dict=payload
            ))
            if len(results) >= limit:
                break
        return results
    
    def close(self):
        """Close the store (no-op for memory store)."""
        pass