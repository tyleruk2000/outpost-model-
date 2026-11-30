"""Separate reads can only be joined as source evidence when their vocabulary agrees."""
import hashlib
import json

from modellab.tokenisers.char import CharTokeniser
from test_tokenisers_char import dataset_of


def test_optional_revision_names_the_exact_vocabulary_rules_and_encoding(lab, tmp_path):
    dataset_id = dataset_of(lab, tmp_path, "ab" * 50)
    made = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char"}).json()
    route = f"/api/tokenisers/{made['id']}"
    path = lab.data_dir / "tokenisers" / made["id"] / "tokeniser.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    plain = lab.client.get(route + "/vocab").json()
    vocabulary = lab.client.get(route + "/vocab", params={"with_revision": True}).json()
    assert vocabulary == {"revision": digest, "tokens": plain}
    assert lab.client.get(route + "/merges", params={"with_revision": True}).json() == {"revision": digest, "merges": []}
    encoded = lab.client.post(route + "/encode", params={"with_revision": True}, json={"text": "a☃b"}).json()
    assert encoded == {"revision": digest, **lab.client.post(route + "/encode", json={"text": "a☃b"}).json()}

    # Same catalogue ID, new mapping: a consumer must not explain these IDs using
    # the vocabulary it previously fetched. The revision follows the bytes read.
    path.write_text(json.dumps(CharTokeniser.train("bc").to_json()))
    replaced = lab.client.post(route + "/encode", params={"with_revision": True}, json={"text": "a☃b"}).json()
    assert replaced["revision"] == hashlib.sha256(path.read_bytes()).hexdigest() != digest
    assert replaced["tokens"] != encoded["tokens"]
