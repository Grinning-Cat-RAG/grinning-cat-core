"""Batch sizes of the ingestion embedding phase.

The embedding phase embeds texts and writes/deletes vector-DB points in bounded batches so that a large source does not
load every text, vector or point at once. Both sizes are read from the environment at call time (no caching), so a
change of the environment is picked up by the next call.
"""
from cat.env import get_env_int

DEFAULT_EMBED_BATCH_SIZE = 64
DEFAULT_POINT_BATCH_SIZE = 256


def embed_batch_size() -> int:
    """Max texts sent to the embedder in one call, configured by ``CAT_INGESTION_EMBED_BATCH_SIZE``.

    ``CAT_INGESTION_EMBED_BATCH_SIZE`` when set and positive, otherwise :data:`DEFAULT_EMBED_BATCH_SIZE`.
    """
    configured = get_env_int("CAT_INGESTION_EMBED_BATCH_SIZE")
    if configured is None or configured <= 0:
        return DEFAULT_EMBED_BATCH_SIZE
    return configured


def point_batch_size() -> int:
    """Max points written to or deleted from the vector database in one call, configured by
    ``CAT_INGESTION_POINT_BATCH_SIZE``.

    ``CAT_INGESTION_POINT_BATCH_SIZE`` when set and positive, otherwise :data:`DEFAULT_POINT_BATCH_SIZE`.
    """
    configured = get_env_int("CAT_INGESTION_POINT_BATCH_SIZE")
    if configured is None or configured <= 0:
        return DEFAULT_POINT_BATCH_SIZE
    return configured
