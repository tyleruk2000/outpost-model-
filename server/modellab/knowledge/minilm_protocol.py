"""Bounds and provenance for Knowledge's isolated base MiniLM protocol."""

REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LICENCE = "Apache-2.0"
POLICY = "fp32-eager-rust-wordpiece-stretches-v1"
EVIDENCE_VERSION = 1
DIMENSIONS = 384
MAX_PASSAGES = 512
MAX_STRETCHES = 2048
MAX_IDS = 256
MAX_BATCH = 32
DEADLINE_SECONDS = 180
MAX_INPUT_BYTES = 8 * 1024**2
MAX_RESULT_BYTES = 32 * 1024**2
TOTAL_ASSET_BYTES = 91_578_415
PACKAGE_VERSIONS = {"torch": "2.15.0", "tokenizers": "0.22.2", "transformers": "4.57.6", "safetensors": "0.8.0"}
