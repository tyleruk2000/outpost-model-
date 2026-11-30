"""Interactive bounds for counting, persistent records and a single continuation."""

MAX_TRAIN_IDS = 1_300_000
MAX_VAL_IDS = 500_000
MAX_SOURCE_BYTES = 4 * 1024**2
MAX_VOCAB = 8192
MAX_ARTIFACT_BYTES = 96 * 1024**2
MAX_TOKENISER_BYTES = 1024**2
MAX_PIECE_BYTES = 256
MAX_EXPANDED_BYTES = 1024**2
MAX_PROMPT_BYTES = 4096
MAX_PROMPT_IDS = 8192
MAX_NEW_TOKENS = 4096

def advertised():
    return {"max_training_tokens": MAX_TRAIN_IDS, "max_validation_tokens": MAX_VAL_IDS,
            "max_source_bytes": MAX_SOURCE_BYTES, "max_vocab_size": MAX_VOCAB,
            "max_artifact_bytes": MAX_ARTIFACT_BYTES, "max_prompt_bytes": MAX_PROMPT_BYTES,
            "max_prompt_ids": MAX_PROMPT_IDS, "max_new_tokens": MAX_NEW_TOKENS,
            "max_tokeniser_bytes": MAX_TOKENISER_BYTES, "max_token_piece_bytes": MAX_PIECE_BYTES,
            "max_expanded_token_bytes": MAX_EXPANDED_BYTES, "default_new_tokens": 256}
