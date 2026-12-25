"""Interactive knowledge-base limits, also published in the catalogue."""

from modellab.knowledge.ollama_transport import CONNECT_SECONDS, IDLE_SECONDS
from modellab.text_limits import KNOWLEDGE_QUESTION

MAX_SOURCE_BYTES = 512 * 1024
MAX_RECORDS = 128
MAX_CHUNKS = 512
MAX_SNAPSHOT_BYTES = 8 * 1024**2
MAX_SEARCH_BYTES = 32 * 1024**2
MAX_COMPARISON_BYTES = 64 * 1024**2
MAX_REQUEST_BYTES = 64 * 1024
MAX_METADATA_BYTES = 2 * 1024**2
MAX_SHARD_BYTES = 8 * 1024**2
MAX_LABEL_BYTES = 4096
MIN_CHUNK_SIZE = 32
MAX_CHUNK_SIZE = 2000
MAX_TOP_K = 10
MAX_QUESTION_CHARS = KNOWLEDGE_QUESTION.characters
MAX_QUESTION_BYTES = KNOWLEDGE_QUESTION.bytes
EXPERIMENT_SECONDS = 180
# Ollama's waits are defined once, in the transport (``ollama_transport.py``), and published here.
IDLE_READ_SECONDS = IDLE_SECONDS
MAX_RETAINED_JOBS = 64

LIMITS = {
    "source_bytes": MAX_SOURCE_BYTES,
    "records": MAX_RECORDS,
    "chunks": MAX_CHUNKS,
    "snapshot_bytes": MAX_SNAPSHOT_BYTES,
    "search_bytes": MAX_SEARCH_BYTES,
    "comparison_bytes": MAX_COMPARISON_BYTES,
    "request_bytes": MAX_REQUEST_BYTES,
    "metadata_bytes": MAX_METADATA_BYTES,
    "shard_bytes": MAX_SHARD_BYTES,
    "chunk_size_min": MIN_CHUNK_SIZE,
    "chunk_size_max": MAX_CHUNK_SIZE,
    "top_k_max": MAX_TOP_K,
    "question_characters": MAX_QUESTION_CHARS,
    "question_bytes": MAX_QUESTION_BYTES,
    "experiment_seconds": EXPERIMENT_SECONDS,
    "connect_seconds": CONNECT_SECONDS,
    "idle_read_seconds": IDLE_READ_SECONDS,
}
