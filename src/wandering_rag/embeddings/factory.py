import os
from wandering_rag.embeddings.base import EmbeddingProvider
from wandering_rag.embeddings.types import EmbeddingProviderType


def create_embedding_provider(
        provider_type : EmbeddingProviderType = None, 
        model_name : str = None
    ) -> EmbeddingProvider:
    """
    Create an embedding provider based on the specified type.
    :param settings: The settings for the embedding provider.
    :return: An instance of the specified embedding provider.
    """
    # Read from environment variables for testing
    if provider_type is None:
        env_type = os.environ.get("EMBEDDING_PROVIDER", "")
        if env_type.lower() == "fastembed":
            provider_type = EmbeddingProviderType.FASTEMBED
        elif env_type.lower() == "mock":
            provider_type = EmbeddingProviderType.MOCK
        else:
            provider_type = EmbeddingProviderType.SENTENCE_TRANSFORMERS
    
    if model_name is None:
        env_model = os.environ.get("EMBEDDING_MODEL", "")
        if env_model:
            model_name = env_model
        elif provider_type == EmbeddingProviderType.FASTEMBED:
            model_name = "BAAI/bge-small-en-v1.5"
        elif provider_type == EmbeddingProviderType.MOCK:
            model_name = "mock"
        else:
            model_name = "BAAI/bge-large-zh-v1.5"
    
    if provider_type == EmbeddingProviderType.FASTEMBED:
        from wandering_rag.embeddings.fastembed import FastEmbedProvider
        return FastEmbedProvider(model_name)
    elif provider_type == EmbeddingProviderType.SENTENCE_TRANSFORMERS:
        from wandering_rag.embeddings.sentence_transformers import SentenceTransformerProvider
        return SentenceTransformerProvider(model_name)
    elif provider_type == EmbeddingProviderType.MOCK:
        from wandering_rag.embeddings.mock import MockEmbeddingProvider
        return MockEmbeddingProvider(model_name)
    else:
        raise ValueError(f"Unsupported embedding provider: {provider_type}")