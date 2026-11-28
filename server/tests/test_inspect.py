"""Inspection: what happened inside a trained model for one prompt, for Explore."""

import pytest
import torch

from modellab.kinds import registry
from modellab.training.runs import RunStore
from test_kinds import DummyKind

PARTS = ["embeddings", "attention_row", "attention_layer", "layers", "odds"]
PROMPT = "The quick brown fox"


@pytest.fixture
def lab(trained_lab):
    """The shared app with a trained run (see conftest)."""
    return trained_lab


@pytest.fixture
def run(trained_run) -> dict:
    return trained_run


def inspect(lab, run, **body):
    return lab.client.post("/api/inspect", json={"run_id": run["id"], "text": PROMPT, **body})


def ok(response) -> dict:
    assert response.status_code == 200, response.json()
    return response.json()


def error_code(response, status: int = 400) -> str:
    assert response.status_code == status, response.json()
    return response.json()["error"]["code"]


def test_lens_at_last_layer_matches_odds(lab, run):
    result = ok(inspect(lab, run, parts=["layers", "odds"]))
    lens, raw = result["layers"]["lens"], result["odds"]["raw"]
    arch = result["arch"]
    assert len(lens) == arch["n_layer"] + 1 and all(len(guesses) == 5 for guesses in lens)
    assert lens[-1][0]["id"] == raw[0]["id"]
    assert abs(lens[-1][0]["prob"] - raw[0]["prob"]) < 1e-3
    assert len(raw) == len(result["odds"]["adjusted"]) == 20
    norms = result["layers"]["resid_norm"]
    assert len(norms) == arch["n_layer"] + 1 and all(len(row) == len(result["tokens"]) for row in norms)


def test_layers_trace_the_final_answer_through_every_stage(lab, run):
    result = ok(inspect(lab, run, parts=["layers", "odds"], position=2))
    answer, raw = result["layers"]["answer"], result["odds"]["raw"]
    trace = answer["trace"]
    assert answer["token"] == {"id": raw[0]["id"], "text": raw[0]["text"]}
    assert len(trace) == result["arch"]["n_layer"] + 1
    # After the last block the lens is the model's own output: the answer is its top token.
    assert trace[-1]["rank"] == 1
    assert trace[-1]["prob"] == pytest.approx(raw[0]["prob"], abs=1e-3)
    V = result["arch"]["vocab_size"]
    assert all(isinstance(stage["rank"], int) and 1 <= stage["rank"] <= V for stage in trace)
    assert all(0 <= stage["prob"] <= 1 for stage in trace)
    # Where the answer is among a stage's five guesses, its rank and probability agree with them.
    for guesses, stage in zip(result["layers"]["lens"], trace, strict=True):
        ids = [guess["id"] for guess in guesses]
        if answer["token"]["id"] in ids:
            index = ids.index(answer["token"]["id"])
            assert stage["rank"] == index + 1
            assert stage["prob"] == pytest.approx(guesses[index]["prob"], abs=1e-4)
        else:
            assert stage["rank"] > len(guesses)


def test_odds_are_reshaped_by_temperature_and_top_k(lab, run):
    odds = ok(inspect(lab, run, parts=["odds"], temperature=0.5, top_k=3))["odds"]
    adjusted = odds["adjusted"]
    assert sum(candidate["prob"] for candidate in adjusted[:3]) == pytest.approx(1.0, abs=1e-3)
    assert all(candidate["prob"] == 0 for candidate in adjusted[3:])
    # A lower temperature makes the favourite likelier than the raw odds made it.
    assert adjusted[0]["id"] == odds["raw"][0]["id"] and adjusted[0]["prob"] > odds["raw"][0]["prob"]


def test_attention_row_sums_to_one(lab, run):
    result = ok(inspect(lab, run, parts=["attention_row"], position=5))
    assert result["position"] == 5
    T = len(result["tokens"])
    rows = result["attention_row"]
    assert len(rows) == result["arch"]["n_layer"]
    for layer in rows:
        assert len(layer) == result["arch"]["n_head"]
        for row in layer:
            assert len(row) == T
            assert sum(row) == pytest.approx(1.0, abs=1e-3)
            assert all(weight == 0 for weight in row[6:])


def test_attention_layer_is_one_heads_pattern(lab, run):
    result = ok(inspect(lab, run, parts=["attention_layer", "attention_row"], layer=1, head=1))
    T = len(result["tokens"])
    pattern = result["attention_layer"]
    assert len(pattern) == T and all(len(row) == T for row in pattern)
    # The last token's row of the pattern is that head's attention row (position defaults to the last).
    assert result["position"] == T - 1
    assert pattern[-1] == result["attention_row"][1][1]
    assert all(pattern[i][j] == 0 for i in range(T) for j in range(i + 1, T))


def test_embeddings_sum_is_token_plus_position(lab, run):
    result = ok(inspect(lab, run, parts=["embeddings"]))
    embeddings = result["embeddings"]
    T, C = len(result["tokens"]), result["arch"]["n_embd"]
    for name in ("token", "position", "sum"):
        assert len(embeddings[name]) == T and all(len(row) == C for row in embeddings[name])
    for t in range(T):
        for c in range(C):
            expected = embeddings["token"][t][c] + embeddings["position"][t][c]
            assert embeddings["sum"][t][c] == pytest.approx(expected, abs=2e-4)
    # Floats are rounded to 4 decimal places.
    assert all(round(value, 4) == value for value in embeddings["token"][0])


def test_long_prompt_is_truncated_to_context(lab, run):
    text = ("abcdefghij" * 50)[:500]
    result = ok(lab.client.post("/api/inspect", json={"run_id": run["id"], "text": text, "parts": ["odds"]}))
    assert len(result["tokens"]) == 64 and result["truncated"] is True
    # The last tokens are kept: generation reads the end of a text.
    assert "".join(token["text"] for token in result["tokens"]) == text[-64:]
    assert result["position"] == 63
    assert ok(inspect(lab, run))["truncated"] is False


def test_unknown_characters_are_reported(lab, run):
    response = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": "ab☃c"})
    result = ok(response)
    assert result["unknown"] == [2]
    assert ok(inspect(lab, run))["unknown"] == []


def test_empty_prompt_is_refused(lab, run):
    response = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": ""})
    assert error_code(response) == "empty_prompt"


def test_bad_position_and_layer_are_refused(lab, run):
    T = len(PROMPT)
    for position in (T, -1):
        assert error_code(inspect(lab, run, position=position)) == "bad_position"
    response = inspect(lab, run, parts=["attention_layer"], layer=2)
    assert error_code(response) == "bad_layer" and "layer" in response.json()["error"]["message"]
    response = inspect(lab, run, parts=["attention_layer"], head=2)
    assert error_code(response) == "bad_layer" and "head" in response.json()["error"]["message"]


def test_only_requested_parts_are_returned(lab, run):
    always = {"tokens", "arch", "truncated", "unknown", "position"}
    result = ok(inspect(lab, run))
    assert set(result) == always
    assert result["arch"]["kind"] == "gpt" and result["arch"]["block_size"] == 64
    assert [token["text"] for token in result["tokens"]] == list(PROMPT)
    for part in PARTS:
        assert set(ok(inspect(lab, run, parts=[part]))) == always | {part}
    assert set(ok(inspect(lab, run, parts=PARTS))) == always | set(PARTS)


def test_a_missing_run_or_checkpoint_is_reported(lab, run):
    response = lab.client.post("/api/inspect", json={"run_id": "0123456789ab", "text": PROMPT})
    assert error_code(response, 404) == "run_not_found"
    assert error_code(inspect(lab, run, step=7), 404) == "checkpoint_not_found"
    assert ok(inspect(lab, run, step=30))["tokens"]


def test_vocab_map_and_neighbours(lab, run):
    vocab_size = ok(inspect(lab, run))["arch"]["vocab_size"]
    points = ok(lab.client.get(f"/api/runs/{run['id']}/vocab-map"))
    assert [point["id"] for point in points] == list(range(vocab_size))
    assert all(set(point) == {"id", "text", "x", "y"} for point in points)
    # The picture is the same on every request, and the same at the named step.
    assert ok(lab.client.get(f"/api/runs/{run['id']}/vocab-map", params={"step": 30})) == points
    # Centred: the points average to the origin.
    assert abs(sum(point["x"] for point in points) / vocab_size) < 1e-3

    token_id = points[10]["id"]
    neighbours = ok(lab.client.post(f"/api/runs/{run['id']}/neighbours", json={"token_id": token_id}))
    assert len(neighbours) == 10
    assert token_id not in [neighbour["id"] for neighbour in neighbours]
    similarities = [neighbour["similarity"] for neighbour in neighbours]
    assert similarities == sorted(similarities, reverse=True)
    assert all(-1 <= similarity <= 1 for similarity in similarities)
    assert set(neighbours[0]) == {"id", "text", "similarity"}

    capped = ok(lab.client.post(f"/api/runs/{run['id']}/neighbours", json={"token_id": token_id, "k": 500}))
    assert len(capped) == min(50, vocab_size - 1)
    response = lab.client.post(f"/api/runs/{run['id']}/neighbours", json={"token_id": vocab_size})
    assert error_code(response) == "bad_token"


@pytest.fixture
def dummy_run(lab):
    """A run of the embedding-only dummy kind, with one checkpoint."""
    registry.register(DummyKind())
    store = RunStore(lab.data_dir)
    run = store.create("dummy", {"steps": 3})
    torch.save({"table": torch.randn(26, 4, generator=torch.Generator().manual_seed(0))},
               store.checkpoint_path(run.id, 3))
    yield {"id": run.id}
    registry.unregister("dummy")


def test_a_model_that_cannot_generate_has_no_odds_or_lens(lab, dummy_run):
    for part in ("odds", "layers"):
        response = lab.client.post("/api/inspect", json={"run_id": dummy_run["id"], "text": "cab", "parts": [part]})
        assert error_code(response) == "not_a_generator"
    result = ok(lab.client.post("/api/inspect", json={"run_id": dummy_run["id"], "text": "cab"}))
    assert [token["id"] for token in result["tokens"]] == [2, 0, 1]
    # The embedding table still has a map and neighbours.
    assert len(ok(lab.client.get(f"/api/runs/{dummy_run['id']}/vocab-map"))) == 26
    neighbours = lab.client.post(f"/api/runs/{dummy_run['id']}/neighbours", json={"token_id": 0, "k": 3})
    assert len(ok(neighbours)) == 3


def test_a_capture_the_model_does_not_give_is_reported(lab, dummy_run):
    # The dummy returns token embeddings but no attention (and no position table,
    # which the embeddings part does without: see below).
    for part in ("attention_row",):
        response = lab.client.post("/api/inspect", json={"run_id": dummy_run["id"], "text": "cab", "parts": [part]})
        assert error_code(response) == "capture_unavailable"


def test_a_prompt_can_be_given_as_ids(lab, run):
    by_text = ok(inspect(lab, run, parts=["odds"]))
    ids = [token["id"] for token in by_text["tokens"]]
    by_ids = ok(lab.client.post("/api/inspect", json={"run_id": run["id"], "ids": ids, "parts": ["odds"]}))
    assert by_ids["tokens"] == by_text["tokens"]
    assert by_ids["odds"] == by_text["odds"]


def test_text_or_ids_but_not_both_or_neither(lab, run):
    both = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": "Hi", "ids": [1]})
    assert error_code(both) == "bad_prompt"
    neither = lab.client.post("/api/inspect", json={"run_id": run["id"]})
    assert error_code(neither) == "bad_prompt"
    assert error_code(lab.client.post("/api/inspect", json={"run_id": run["id"], "ids": [10_000]})) == "bad_token"
    assert error_code(lab.client.post("/api/inspect", json={"run_id": run["id"], "ids": [-1]})) == "bad_token"
    assert error_code(lab.client.post("/api/inspect", json={"run_id": run["id"], "ids": []})) == "empty_prompt"


def test_ids_are_used_as_they_are_even_when_text_would_encode_differently(lab, bpe_run):
    merge = bpe_run["merges"][0]
    left, right, merged = merge["left"]["id"], merge["right"]["id"], merge["new"]["id"]
    # The merge's two halves, sent apart: their text re-encodes as the one merged token.
    halves = ok(lab.client.post("/api/inspect", json={"run_id": bpe_run["id"], "ids": [left, right]}))
    assert [token["id"] for token in halves["tokens"]] == [left, right]
    as_text = ok(inspect(lab, bpe_run, text=merge["left"]["text"] + merge["right"]["text"]))
    assert [token["id"] for token in as_text["tokens"]] == [merged]
    # A lone byte that is half of "é" (0xC3 0xA9): shown as the replacement character, kept as it is.
    half = ok(lab.client.post("/api/inspect", json={"run_id": bpe_run["id"], "ids": [0xC3], "parts": ["odds"]}))
    assert half["tokens"] == [{"id": 0xC3, "text": "�"}]
    # Ids beyond the context are cut to the last `block_size`, as text is.
    long = ok(lab.client.post("/api/inspect", json={"run_id": bpe_run["id"], "ids": [left] * 20 + [right]}))
    assert long["truncated"] is True and len(long["tokens"]) == 16 and long["tokens"][-1]["id"] == right


def test_a_model_with_no_position_table_shows_its_token_vectors(lab, dummy_run):
    result = ok(inspect(lab, dummy_run, text="cab", parts=["embeddings"]))
    assert len(result["embeddings"]["token"]) == 3 and all(len(row) == 4 for row in result["embeddings"]["token"])
    assert result["embeddings"]["position"] is None and result["embeddings"]["sum"] is None
    # A capture a panel cannot do without is still refused.
    assert error_code(inspect(lab, dummy_run, text="cab", parts=["attention_row"])) == "capture_unavailable"


def test_a_runs_own_tokeniser_encodes_and_lists_its_vocabulary(lab, run, dummy_run):
    encoded = lab.client.post(f"/api/runs/{dummy_run['id']}/encode", json={"text": "cab"}).json()
    assert [token["id"] for token in encoded["tokens"]] == [2, 0, 1] and encoded["unknown"] == []
    vocab = lab.client.get(f"/api/runs/{dummy_run['id']}/vocab").json()
    assert len(vocab) == 26 and vocab[2] == {"id": 2, "text": "c"}

    # For the GPT the same as its lab tokeniser, and not cut to the context.
    text = "The quick brown fox " * 10
    by_run = lab.client.post(f"/api/runs/{run['id']}/encode", json={"text": text, "step": run["checkpoints"][-1]}).json()
    by_tokeniser = lab.client.post(f"/api/tokenisers/{run['config']['tokeniser_id']}/encode", json={"text": text}).json()
    assert by_run == by_tokeniser and len(by_run["tokens"]) > run["config"]["block_size"]
    assert lab.client.get(f"/api/runs/{run['id']}/vocab").json() == lab.client.get(
        f"/api/tokenisers/{run['config']['tokeniser_id']}/vocab"
    ).json()
    assert lab.client.post("/api/runs/000000000000/encode", json={"text": "x"}).status_code == 404
