"""Mock embedding provider for testing without model downloads."""
import asyncio
from typing import List
from wandering_rag.embeddings.base import EmbeddingProvider


class MockEmbeddingProvider(EmbeddingProvider):
    """
    Mock embedding provider for testing.
    Returns simple hash-based vectors without downloading models.
    """

    def __init__(self, model_name: str = "mock"):
        self.model_name = model_name
        self.dimension = 384  # Standard BGE small dimension

    async def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Embed documents using simple hash-based vectors."""
        embeddings = []
        for doc in documents:
            embeddings.append(self._simple_hash_vector(doc))
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        """Embed a query using simple hash-based vectors."""
        return self._simple_hash_vector(query)

    def _simple_hash_vector(self, text: str) -> List[float]:
        """Create a simple deterministic vector from text using hash."""
        import hashlib
        import numpy as np
        
        # Create a hash of the text
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()
        
        # Convert to a normalized vector
        values = [float(b) / 255.0 for b in hash_bytes]
        
        # Extend to the required dimension
        while len(values) < self.dimension:
            values.extend([float(b) / 255.0 for b in hash_bytes])
        
        # Trim to exact dimension
        values = values[:self.dimension]
        
        # Normalize
        arr = np.array(values)
        arr = arr / (np.linalg.norm(arr) + 1e-8)
        
        return arr.tolist()

    def get_dimension(self):
        """Return the number of dimensions in the embeddings."""
        return self.dimension

    def get_model_name(self):
        """Return the model name."""
        return self.model_name