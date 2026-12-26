"""Fingerprint the actual text, tokeniser bytes and ordered IDs of both training splits."""

import hashlib
import re

import numpy as np
from torch import Tensor

from modellab.datasets import records, store
from modellab.datasets.encoded import EncodeStopped, SPLIT_NAMES
from modellab.datasets.shards import SourceIdentity, TokenSource
from modellab.errors import LabError
from modellab.tokenisers.store import tokeniser_from_bytes, tokeniser_sha256

# Bound transient memory, independently of the length of the corpus.
CHUNK_IDS = 256 * 1024


def mismatch(detail: str) -> LabError:
    """Explain which inputs or saved step failed a provenance check."""
    return LabError("input_evidence_mismatch", detail,
                    "Choose a run and inputs with matching training evidence.", status=409)


def is_v1_evidence(record) -> bool:
    """Whether all the identifiers, digests and separate token counts are present."""
    def digest(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None

    def split_record(split):
        return (isinstance(split, dict) and type(split.get("tokens")) is int and split["tokens"] >= 0
                and digest(split.get("text_sha256")) and digest(split.get("ids_sha256")))

    return (isinstance(record, dict) and type(record.get("version")) is int and record["version"] == 1
            and all(isinstance(record.get(key), str) and record[key] for key in ("dataset_id", "tokeniser_id"))
            and digest(record.get("dataset_fingerprint")) and digest(record.get("tokeniser_sha256"))
            and isinstance(record.get("splits"), dict) and set(record["splits"]) == {"train", "val"}
            and all(split_record(split) for split in record["splits"].values()))


def token_id_sha256(chunks, *, split_name=None, vocab_size=None) -> str:
    """SHA-256 over ordered unsigned little-endian 32-bit IDs, regardless of shard layout.
    With `split_name` and `vocab_size`, an ID outside the vocabulary is refused for that split."""
    return _id_digest(chunks, split_name=split_name, vocab_size=vocab_size)


def _id_digest(chunks, *, split_name=None, vocab_size=None) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        # NumPy promotes a Boolean beside an integer to that integer's type.
        if isinstance(chunk, (list, tuple)) and any(isinstance(value, (bool, np.bool_)) for value in chunk):
            raise mismatch("A Boolean value cannot be used as a token ID.")
        values = np.atleast_1d(chunk.detach().cpu().numpy() if isinstance(chunk, Tensor) else chunk)
        if values.ndim != 1:
            raise mismatch("Expected a one-dimensional stream of token IDs.")
        if not values.size:
            continue
        if values.dtype.kind not in "iu":
            raise mismatch("Expected integers in the token ID stream.")
        smallest, largest = int(values.min()), int(values.max())
        if vocab_size is not None and (smallest < 0 or largest >= vocab_size):
            raise LabError("input_evidence_mismatch", f"A {split_name} token ID is outside the tokeniser's vocabulary.",
                           "Restore the original token files or choose a new token location to encode the dataset again.", 409)
        if smallest < 0 or largest >= 2**32:
            raise mismatch("A token ID is outside the unsigned 32-bit integer range.")
        digest.update(values.astype("<u4", copy=False).tobytes())
    return digest.hexdigest()


def capture_evidence(data_dir, config, tokeniser_bytes, train_ids, val_ids, *, should_stop=None,
                     checked_text=None, max_tokeniser_bytes=None, vocab_size=None) -> dict:
    """Read the live split text and the same open token sequences the model consumes."""
    def check_stop():
        if should_stop is not None and should_stop():
            raise EncodeStopped

    def chunks(ids, split_name):
        if isinstance(ids, TokenSource):
            yield from ids.verified_chunks(split_name, CHUNK_IDS, check_stop)
            return
        for start in range(0, len(ids), CHUNK_IDS):
            check_stop()
            stop = min(start + CHUNK_IDS, len(ids))
            yield ids[start:stop]

    check_stop()
    token_digest = hashlib.sha256(tokeniser_bytes).hexdigest()
    if vocab_size is None:
        vocab_size = tokeniser_from_bytes(tokeniser_bytes).vocab_size
    with store.using_dataset(data_dir, config["dataset_id"]) as dataset:
        splits = {}
        hashes = {}
        for split, ids in (("train", train_ids), ("val", val_ids)):
            admitted = checked_text[split] if checked_text is not None else None
            declared = (admitted.sha256 if admitted and dataset.format_version < 2
                        else store.split_text_sha256(data_dir, dataset, split))
            expected = SourceIdentity(dataset.id, config["tokeniser_id"], token_digest, split, declared,
                                      config.get("token_location_id", "local"))
            if isinstance(ids, TokenSource) and ids.identity is not None and ids.identity != expected:
                raise mismatch(f"The opened {split} reader belongs to different training inputs.")
            if admitted is not None:
                try:
                    measured = store.CheckedText.read_split(
                        data_dir, dataset, split, admitted.utf8_bytes, on_piece=lambda _: check_stop()
                    ).sha256
                except store.TextLimit:
                    raise mismatch(f"The {split} text grew after admission.") from None
                if measured != admitted.sha256:
                    raise mismatch(f"The {split} text changed after admission.")
            else:
                digest = hashlib.sha256()
                for piece in store.iter_source(store.split_source(data_dir, dataset, split)):
                    check_stop()
                    digest.update(piece.encode("utf-8"))
                measured = digest.hexdigest()
            if measured != declared:
                raise mismatch(f"The {split} text differs from its recorded hash.")
            name = SPLIT_NAMES[split]
            id_hash = _id_digest(chunks(ids, name), split_name=name, vocab_size=vocab_size)
            splits[split] = {"text_sha256": declared, "ids_sha256": id_hash, "tokens": len(ids)}
            hashes[records.FILE_SPLITS[split]] = declared
        fingerprint = (dataset.fingerprint if dataset.format_version >= 2 else
                       records.fingerprint(hashes, [], records.SPLIT_RULE))
    check_stop()
    current_digest = tokeniser_sha256(data_dir, config["tokeniser_id"], max_bytes=max_tokeniser_bytes)
    if current_digest != token_digest:
        raise mismatch("The tokeniser changed during input preparation.")
    evidence = {"version": 1, "dataset_id": config["dataset_id"], "dataset_fingerprint": fingerprint,
                "tokeniser_id": config["tokeniser_id"], "tokeniser_sha256": token_digest, "splits": splits}
    if not is_v1_evidence(evidence):
        raise mismatch("The dataset does not have a complete training fingerprint.")
    return evidence
