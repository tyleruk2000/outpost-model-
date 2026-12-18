"""Numerical inspection against separately loaded, authored native CPU saves."""
import csv
import io
import json
import os
import shutil

import numpy as np
import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from test_model_state import error, fixture, manifest, path_for, payload, read_fixture  # noqa: F401
from test_training_lesson import fitted_inputs
from test_training_lesson_inspection import saved_lesson  # noqa: F401


def source(fixture, step=0, private=True):
    lab, run_id = fixture
    pinned = read_fixture(fixture, step=step)
    assert pinned.status_code == 200, pinned.text
    return dict(run_id=run_id, step=step, expected_revision=pinned.json()["revision"], confirm_private=private)


def inspect(lab, operation, **body):
    return lab.client.post(f"/api/model-tensors/{operation}", json=body)


def window(lab, primary, **changes):
    req = dict(primary=primary, name="tok_emb.weight", row=1, column=2, rows=2, columns=3)
    return inspect(lab, "window", **{**req, **changes})


def test_catalogue_contains_real_unique_parameters_and_named_aliases(fixture, monkeypatch):
    lab, _ = fixture
    primary = source(fixture)
    saved = payload(fixture)
    load = torch.load
    loads = []

    def count_load(*args, **kwargs):
        loads.append(kwargs)
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", count_load)
    rng = torch.random.get_rng_state()
    response = inspect(lab, "catalogue", primary=primary)
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    result = response.json()
    model = saved["model"]
    catalogue = {item["name"]: item for item in result["tensors"]}
    assert set(catalogue) == model.keys() - {"head.weight"}
    for name, entry in catalogue.items():
        tensor = model[name]
        assert entry["shape"] == list(tensor.shape)
        assert entry["dtype"] == "float32"
        assert entry["elements"] == tensor.numel()
        assert entry["payload_bytes"] == tensor.nbytes
    assert catalogue["tok_emb.weight"]["aliases"] == ["head.weight"]
    assert sum(entry["elements"] for entry in catalogue.values()) == result["manifest"]["architecture"]["parameter_count"]
    assert sum(entry["payload_bytes"] for entry in catalogue.values()) == result["manifest"]["architecture"]["parameter_bytes"]
    assert result["manifest"]["file_bytes"] == path_for(fixture).stat().st_size
    assert result["manifest"]["revision"] == primary["expected_revision"]
    assert loads == [{"weights_only": True, "map_location": "cpu"}]
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert not any(key in response.text for key in ("batch_rng", "cpu_rng", "sample_prompt", str(lab.data_dir)))


def test_window_pair_compares_identical_coordinates_and_full_population(fixture):
    lab, _ = fixture
    primary, comparison = source(fixture), source(fixture, 24)
    a, b = (payload(fixture, step)["model"]["tok_emb.weight"].numpy() for step in (0, 24))
    response = window(lab, primary, comparison=comparison, name="head.weight")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["scope"] == "parameter_window"
    assert result["order"] == "row-major"
    assert result["axes"] == ["row", "column"]
    assert result["window"] == dict(row=1, column=2, rows=2, columns=3)
    assert result["tensor"]["name"] == "tok_emb.weight"
    assert result["name"] == "head.weight"
    for arm, source_info, tensor in (("primary", primary, a), ("comparison", comparison, b)):
        assert result[arm]["source"] == dict(run_id=source_info["run_id"], step=source_info["step"],
                                               revision=source_info["expected_revision"], format="checkpoint")
        assert result[arm]["values"] == tensor[1:3, 2:5].flatten().tolist()
        stats = result[arm]["statistics"]
        assert stats["scope"] == "full_tensor"
        assert stats["finite"] == tensor.size and stats["nonfinite"] == 0
        assert stats["minimum"] == float(tensor.min())
        assert stats["maximum"] == float(tensor.max())
        assert stats["mean"] == pytest.approx(tensor.mean(dtype="float64"), abs=1e-14)
        assert stats["population_stddev"] == pytest.approx(tensor.std(dtype="float64"), abs=1e-14)
        edges = stats["histogram"]["edges"]
        assert len(edges) == 33
        assert stats["histogram"]["counts"] == np.histogram(tensor.astype("float64"), edges)[0].tolist()
    a_window, b_window = (t[1:3, 2:5].astype("float64") for t in (a, b))
    assert result["difference"]["values"] == (b_window - a_window).flatten().tolist()
    assert result["difference"]["operation"] == "B-A"


def test_vector_constants_and_nonfinite_values(fixture):
    lab, _ = fixture
    primary = source(fixture)
    result = window(lab, primary, name="ln_f.weight", row=0, rows=1, column=2, columns=3).json()
    assert result["axes"] == ["index"]
    assert result["primary"]["values"] == [1.0] * 3
    statistics = result["primary"]["statistics"]
    assert statistics["population_stddev"] == 0.0
    assert statistics["histogram"] == {"edges": [1.0, 1.0], "counts": [result["tensor"]["elements"]]}
    error(window(lab, primary, name="ln_f.weight"), 422, "tensor_window_invalid")

    saved = payload(fixture)
    saved["model"]["tok_emb.weight"][1, 2:5] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    torch.save(saved, path_for(fixture))
    changed = source(fixture)
    got = window(lab, changed, comparison=source(fixture, 24))
    assert got.status_code == 200, got.text
    result = got.json()
    assert result["primary"]["values"][:3] == ["nan", "+inf", "-inf"]
    assert result["difference"]["values"][:3] == [None, None, None]
    stats = result["primary"]["statistics"]
    assert stats["nonfinite"] == 3
    assert stats["finite"] == result["tensor"]["elements"] - 3
    assert sum(stats["histogram"]["counts"]) == stats["finite"]


@pytest.mark.parametrize("changes", [
    {"row": -1}, {"column": -1}, {"rows": 0}, {"columns": 0}, {"columns": 1025}, {"rows": 33, "columns": 32},
    {"row": True}, {"rows": 1.0}, {"rows": "1"}, {"column": 1024}, {"row": 10**18}, {"path": "/anything"}, {"name": "../model"},
])
def test_rejects_unbounded_invalid_and_coerced_requests(fixture, changes):
    lab, _ = fixture
    assert window(lab, source(fixture), **changes).status_code == 422


def test_private_permissions_and_both_revisions_are_checked(fixture, monkeypatch):
    lab, _ = fixture
    a, b = source(fixture), source(fixture, 24)
    loads = 0
    load = torch.load
    replace = path_for(fixture).with_suffix(".replacement")
    shutil.copyfile(path_for(fixture), replace)

    def replace_during_second(*args, **kwargs):
        nonlocal loads
        result = load(*args, **kwargs)
        loads += 1
        if loads == 2:
            os.replace(replace, path_for(fixture))
        return result

    monkeypatch.setattr(torch, "load", replace_during_second)
    for arm in ("primary", "comparison"):
        args = {"primary": a, "comparison": b}
        args[arm] = {**args[arm], "confirm_private": False}
        error(inspect(lab, "window", **args, name="tok_emb.weight", row=1, column=2, rows=2, columns=3),
              403, "private_training_data")
    assert loads == 0
    error(window(lab, a, comparison=b), 409, "checkpoint_changed")
    assert loads == 2
    error(inspect(lab, "export", primary=a, name="tok_emb.weight", row=1, column=2, rows=2, columns=3, format="npz"),
          409, "checkpoint_changed")
    assert window(lab, b).status_code == 200


@pytest.mark.parametrize("format", ["json", "csv", "npz"])
def test_export_round_trip_with_exact_pair_values_and_identity(fixture, format):
    lab, _ = fixture
    a, b = source(fixture), source(fixture, 24)
    result = window(lab, a, comparison=b).json()
    out = inspect(lab, "export", primary=a, comparison=b, name="tok_emb.weight", row=1, column=2, rows=2,
                  columns=3, format=format)
    assert out.status_code == 200, out.text if format != "npz" else out.status_code
    assert out.headers["content-disposition"].endswith(f'.{format}"')
    assert out.headers["Cache-Control"] == "no-store"
    assert len(out.content) < 10000
    assert all(secret not in out.content for secret in (b"sample_prompt", b"batch_rng", str(lab.data_dir).encode()))
    if format == "json":
        raw = out.json()
        assert raw["window"] == result["window"]
        assert raw["primary"]["source"] == result["primary"]["source"]
        assert raw["primary"]["values"] == result["primary"]["values"]
        assert raw["comparison"]["values"] == result["comparison"]["values"]
        assert raw["difference"]["values"] == result["difference"]["values"]
        assert "statistics" not in raw["primary"]
    elif format == "csv":
        rows = list(csv.DictReader(io.StringIO(out.text)))
        assert [(int(row["row"]), int(row["column"])) for row in rows] == [(r, c) for r in (1, 2) for c in (2, 3, 4)]
        for col, arm in (("a_value", "primary"), ("b_value", "comparison"), ("delta_b_minus_a", "difference")):
            assert [float(row[col]) for row in rows] == result[arm]["values"]
        assert all(row["a_revision"] == a["expected_revision"] and row["b_revision"] == b["expected_revision"] for row in rows)
        assert all(row["tensor"] == "tok_emb.weight" and json.loads(row["shape"]) == result["tensor"]["shape"] for row in rows)
    else:
        with np.load(io.BytesIO(out.content), allow_pickle=False) as bundle:
            assert bundle["a"].shape == (2, 3) and bundle["a"].dtype == np.float32
            assert bundle["b"].shape == (2, 3) and bundle["b"].dtype == np.float32
            assert bundle["delta_b_minus_a"].shape == (2, 3) and bundle["delta_b_minus_a"].dtype == np.float64
            assert bundle["a"].ravel().tolist() == result["primary"]["values"]
            assert bundle["b"].ravel().tolist() == result["comparison"]["values"]
            assert bundle["delta_b_minus_a"].ravel().tolist() == result["difference"]["values"]
            metadata = json.loads(bundle["metadata"].item())
            assert metadata["primary"]["source"] == result["primary"]["source"]
            assert metadata["comparison"]["source"] == result["comparison"]["source"]
            assert metadata["window"] == result["window"]
            assert "values" not in metadata["primary"]


def test_untied_disabled_snapshot_and_incompatible_builds(fixture):
    lab, _ = fixture
    settings = {**TINY_RUN_CONFIG, **fitted_inputs(lab), "steps": 3, "snapshot_interval": 1,
                "checkpoint_interval": 3, "batch_size": 2, "block_size": 8, "warmup_steps": 1,
                "use_mlp": False, "tie_weights": False, "use_position": False, "use_residual": False,
                "use_layer_norm": False, "use_causal_mask": False}
    run_id = train_to_completion(lab, settings)
    saved = manifest(lab, run_id, step=1).json()
    right = dict(run_id=run_id, step=1, expected_revision=saved["revision"], confirm_private=False)
    catalogue = inspect(lab, "catalogue", primary=right)
    assert catalogue.status_code == 200, catalogue.text
    rows = {t["name"]: t for t in catalogue.json()["tensors"]}
    assert rows["head.weight"]["aliases"] == rows["tok_emb.weight"]["aliases"] == []
    assert all(not any(name_part in name for name_part in (".ln_", "mlp", "pos_emb", "ln_f")) for name in rows)
    assert catalogue.json()["manifest"]["format"] == "snapshot"
    error(window(lab, source(fixture), comparison=right), 409, "tensor_comparison_incompatible")
    error(window(lab, right, name="pos_emb.weight"), 422, "tensor_window_invalid")


def test_verified_adamw_moments_follow_real_native_names_and_optional_state(fixture):
    lab, _ = fixture
    initial, final = source(fixture), source(fixture, 24)
    rng = torch.random.get_rng_state()
    first = inspect(lab, "catalogue", primary=initial).json()["optimiser"]
    assert first["status"] == "empty"
    assert first["states"] == []
    result = inspect(lab, "catalogue", primary=final).json()
    optim = result["optimiser"]
    assert optim["status"] == "verified"
    assert optim["algorithm"] == "AdamW"
    saved = payload(fixture, 24)
    groups = saved["optimiser"]["param_groups"]
    assert optim["group_learning_rates"] == [group["lr"] for group in groups]
    # Native save order, built independently from writer rule and native tensors.
    model = saved["model"]
    parameters = {name: weights for name, weights in model.items() if name != "head.weight"}
    decayed = [name for name, value in parameters.items() if value.ndim >= 2]
    other = [name for name, value in parameters.items() if value.ndim < 2]
    expected = {}
    for index, names in enumerate((decayed, other)):
        for name, identifier in zip(names, groups[index]["params"], strict=True):
            raw = saved["optimiser"]["state"].get(identifier)
            assert raw is not None
            expected[name] = (int(raw["step"].item()), index)
    assert {item["name"]: (item["step"], item["group"]) for item in optim["states"]} == expected

    count = groups[0]["params"][decayed.index("tok_emb.weight")]
    moments = saved["optimiser"]["state"][count]
    for kind, native in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
        observed = window(lab, final, array=kind, name="head.weight")
        assert observed.status_code == 200, observed.text
        body = observed.json()
        assert body["array"] == kind
        assert body["scope"] == "optimiser_moment_window"
        assert body["primary"]["optimiser_step"] == int(moments["step"].item())
        assert body["primary"]["values"] == moments[native][1:3, 2:5].flatten().tolist()
        error(window(lab, initial, array=kind), 409, "tensor_optimiser_unavailable")
    assert torch.equal(torch.random.get_rng_state(), rng)


@pytest.mark.parametrize("damage", ["groups", "group_tensor", "shape", "dtype", "step", "weight_alias"])
def test_unknown_optimiser_mapping_leaves_weights_available(fixture, damage):
    lab, _ = fixture
    saved = payload(fixture, 24)
    optim = saved["optimiser"]
    if damage == "groups":
        optim["param_groups"][0]["params"][:2] = reversed(optim["param_groups"][0]["params"][:2])
    elif damage == "group_tensor":
        optim["param_groups"][0]["betas"] = (torch.zeros(2, dtype=torch.float32), 0.999)
    else:
        key = optim["param_groups"][0]["params"][0]
        state = optim["state"][key]
        if damage == "shape":
            state["exp_avg"] = torch.zeros(2, dtype=torch.float32)
        elif damage == "dtype":
            state["exp_avg"] = torch.zeros(state["exp_avg"].shape, dtype=torch.uint8)
        elif damage == "step":
            state["step"] = torch.tensor(float("nan"))
        else:
            state["exp_avg"] = saved["model"]["tok_emb.weight"]
    torch.save(saved, path_for(fixture, 24))
    saved_source = source(fixture, 24)
    response = inspect(lab, "catalogue", primary=saved_source)
    assert response.status_code == 200, response.text
    availability = response.json()["optimiser"]
    assert availability["status"] == "unavailable"
    assert availability["algorithm"] is None and not availability["states"]
    assert availability["reason"]
    assert window(lab, saved_source).status_code == 200
    error(window(lab, saved_source, array="first_moment"), 409, "tensor_optimiser_unavailable")


def test_partial_optimiser_state_keeps_only_present_counters_and_moments(fixture):
    lab, _ = fixture
    saved = payload(fixture, 24)
    optim = saved["optimiser"]
    del optim["state"][optim["param_groups"][0]["params"][0]]
    torch.save(saved, path_for(fixture, 24))
    saved_source = source(fixture, 24)
    response = inspect(lab, "catalogue", primary=saved_source)
    assert response.status_code == 200, response.text
    availability = response.json()["optimiser"]
    assert availability["status"] == "verified"
    assert "tok_emb.weight" not in {state["name"] for state in availability["states"]}
    error(window(lab, saved_source, array="first_moment"), 409, "tensor_optimiser_unavailable")
    assert window(lab, saved_source, array="second_moment", name="pos_emb.weight").status_code == 200


def test_compare_across_runs_checks_frozen_pieces_even_at_same_shape(lab):
    def tokeniser_for(letter):
        text = "".join(f"Window {i}: two red fo{letter}es and a blue heron.\n" for i in range(45))
        dataset = lab.client.post("/api/datasets", json={
            "name": "Authored vocabulary comparison", "sources": [{"type": "text", "title": "Notes", "text": text}],
        }).json()
        tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
        assert dataset["status"] == tokeniser["status"] == "ready"
        return {"dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]}

    settings = {**TINY_RUN_CONFIG, "steps": 2, "checkpoint_interval": 2, "batch_size": 2,
                "n_layer": 1, "n_head": 2, "n_embd": 32, "block_size": 8, "warmup_steps": 1}
    left_data, right_data = tokeniser_for("x"), tokeniser_for("z")
    a = train_to_completion(lab, {**settings, **left_data})
    b = train_to_completion(lab, {**settings, **right_data})
    c = train_to_completion(lab, {**settings, **left_data, "seed": 14})
    views = [manifest(lab, run_id, step=2).json() for run_id in (a, b, c)]
    assert views[0]["architecture"] == views[1]["architecture"] == views[2]["architecture"]
    assert views[0]["tokeniser"]["sha256"] == views[2]["tokeniser"]["sha256"] != views[1]["tokeniser"]["sha256"]
    a_req, b_req, c_req = [dict(run_id=view["run_id"], step=2, expected_revision=view["revision"], confirm_private=False)
                            for view in views]
    error(window(lab, a_req, comparison=b_req), 409, "tensor_comparison_incompatible")
    assert window(lab, a_req, comparison=c_req).status_code == 200


def test_fully_nonfinite_tensor_has_no_finite_statistics_and_exports(fixture):
    lab, _ = fixture
    saved = payload(fixture)
    saved["model"]["ln_f.weight"].fill_(float("nan"))
    torch.save(saved, path_for(fixture))
    req = dict(primary=source(fixture), name="ln_f.weight", row=0, column=2, rows=1, columns=3)
    res = inspect(lab, "window", **req)
    assert res.status_code == 200, res.text
    start = res.json()
    stats = start["primary"]["statistics"]
    assert stats == {
        "scope": "full_tensor", "finite": 0, "nonfinite": start["tensor"]["elements"],
        "minimum": None, "maximum": None, "mean": None, "population_stddev": None,
        "histogram": {"edges": [], "counts": []},
    }
    result = inspect(lab, "export", **req, format="npz")
    assert result.status_code == 200
    with np.load(io.BytesIO(result.content), allow_pickle=False) as bundle:
        assert bundle["a"].shape == (3,)
        assert np.isnan(bundle["a"]).all()
        assert json.loads(bundle["metadata"].item())["axes"] == ["index"]


def test_observation_releases_weight_and_moment_access_after_callback(fixture):
    from modellab.inspect.checkpoint import Source, StateRequest, observe
    from modellab.inspect.checkpoint_tensors import Window

    lab, run_id = fixture
    pinned = source(fixture, 24)
    expected = pinned["expected_revision"]
    req = StateRequest(step=24, expected_revision=expected, confirm_private=True)
    retained = []
    rectangle = Window(1, 2, 2, 3)

    def read(view):
        retained.append(view)
        return view.moment_window("tok_emb.weight", "first_moment", rectangle)

    (result, step), = observe(lab.data_dir, (Source(run_id, req, include_optimiser=True),), read)
    assert len(result.values) == 6 and step == 24
    [view] = retained
    assert view.manifest.revision == expected
    for access in (
        view.tensor_catalogue,
        view.optimiser_info,
        lambda: view.tensor_window("tok_emb.weight", rectangle),
        lambda: view.moment_window("tok_emb.weight", "first_moment", rectangle),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            access()


def test_maximum_window_remains_bounded_with_two_arms(fixture):
    lab, _ = fixture
    a, b = source(fixture), source(fixture, 24)
    req = dict(primary=a, comparison=b, name="blocks.0.attn.qkv.weight", row=0, column=0, rows=32, columns=32)
    res = inspect(lab, "window", **req)
    assert res.status_code == 200, res.text
    payload = res.json()
    assert all(len(payload[arm]["values"]) == 1024 for arm in ("primary", "comparison", "difference"))
    assert len(res.content) < 90_000
    csv_file = inspect(lab, "export", **req, format="csv")
    assert csv_file.status_code == 200 and len(csv_file.content) < 400_000
    assert sum(1 for _ in csv.DictReader(io.StringIO(csv_file.text))) == 1024


def test_tensor_routes_cap_body_and_require_an_explicit_revision(fixture):
    lab, _ = fixture
    primary = source(fixture)
    for omitted in ("expected_revision", "confirm_private", "step"):
        fields = {k: v for k, v in primary.items() if k != omitted}
        assert inspect(lab, "catalogue", primary=fields).status_code == 422
    response = inspect(lab, "catalogue", primary=primary, padding="x" * 1024)
    error(response, 413, "model_state_request_too_large")
    assert response.headers["Cache-Control"] == "no-store"


def test_token_table_windows_name_their_rows_and_other_tensors_do_not(fixture):
    lab, run_id = fixture
    primary = source(fixture)
    expected = lab.client.get(f"/api/runs/{run_id}/vocab", params={"step": 0}).json()
    for name in ("tok_emb.weight", "head.weight"):
        result = window(lab, primary, name=name, array="weight").json()
        assert [piece["id"] for piece in result["row_pieces"]] == [1, 2]
        assert [piece["text"] for piece in result["row_pieces"]] == [expected[1]["text"], expected[2]["text"]]
    assert window(lab, primary, name="pos_emb.weight").json()["row_pieces"] is None
    exported = inspect(lab, "export", primary=primary, name="tok_emb.weight", row=1, column=2, rows=2, columns=3, format="json")
    assert "row_pieces" not in exported.json()


def test_vocabulary_names_every_row_id_of_the_pinned_save_and_respects_private_consent(fixture):
    lab, run_id = fixture
    primary = source(fixture)
    response = inspect(lab, "vocabulary", primary=primary)
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    result = response.json()
    assert result["source"] == dict(run_id=run_id, step=0, revision=primary["expected_revision"], format="checkpoint")
    vocab = payload(fixture)["model"]["tok_emb.weight"].shape[0]
    assert [piece["id"] for piece in result["pieces"]] == list(range(vocab))
    expected = lab.client.get(f"/api/runs/{run_id}/vocab", params={"step": 0}).json()
    assert [piece["text"] for piece in result["pieces"]] == [token["text"] for token in expected]
    assert {piece["kind"] for piece in result["pieces"]} <= {"piece", "unknown", "partial_utf8"}
    error(inspect(lab, "vocabulary", primary={**primary, "confirm_private": False}), 403, "private_training_data")
    error(inspect(lab, "vocabulary", primary={**primary, "expected_revision": "0" * 64}), 409,
          inspect(lab, "window", primary={**primary, "expected_revision": "0" * 64}, name="tok_emb.weight",
                  row=0, column=0, rows=1, columns=1).json()["error"]["code"])


def test_a_window_start_is_limited_by_the_parameter_s_own_shape_not_8192(fixture):
    """lab-06k: a start at row or column 8,192 was refused even in a larger matrix (GPT-2's
    token embedding has 50,257 rows). The parameter's shape is now the only limit."""
    from modellab.inspect.model_tensor_routes import WindowRequest

    primary = source(fixture)
    accepted = WindowRequest(primary=primary, name="tok_emb.weight", row=50_000, column=9_000, rows=1, columns=1)
    assert (accepted.row, accepted.column) == (50_000, 9_000)
    beyond = window(fixture[0], primary, row=50_000, rows=1, columns=1)
    # Refused by the shape check (the matrix has far fewer rows), not by a fixed limit.
    assert beyond.json()["error"]["code"] == "tensor_window_invalid", beyond.text


def test_a_block_parameter_is_named_by_its_layer_counted_from_0_as_its_name_counts():
    """DESIGN.md, "Numbering the parts of a model": `blocks.0` is Layer 0 on every screen."""
    from modellab.inspect.checkpoint_tensors import _role

    assert _role("blocks.0.attn.qkv.weight", ()) == "Layer 0 query, key and value projection"
    assert _role("blocks.3.mlp.proj.bias", ()) == "Layer 3 feed-forward projection bias"


def test_the_guide_snippet_that_names_every_token_id_runs_as_written(lab, capsys):
    """docs/inspect-model-numbers.md, "Name every token ID": its lines run unchanged
    against a byte-pair save, and what the guide says about `bytes_hex` holds."""
    import re
    from pathlib import Path

    from test_model_targets import make_run, source as pin

    guide = (Path(__file__).resolve().parents[2] / "docs" / "inspect-model-numbers.md").read_text(encoding="utf-8")
    section = guide[guide.index("### Name every token ID"):]
    snippet = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    run_id, *_ = make_run(lab, kind="bpe")

    class Lab:
        def request(self, path, body):
            response = lab.client.post(path, json=body)
            assert response.status_code == 200, response.text
            return response.json()

    exec(snippet, {"lab": Lab(), "start": pin(lab, run_id, 0), "json": json})
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Vocabulary source: ") and run_id in lines[0]
    assert len(lines) == 6
    pieces = Lab().request("/api/model-tensors/vocabulary", {"primary": pin(lab, run_id, 0)})["pieces"]
    # Only a token that is part of a character carries its bytes.
    assert all((piece["bytes_hex"] is not None) == (piece["kind"] == "partial_utf8") for piece in pieces)
    assert "only for a `partial_utf8` token" in section.split("\n## ")[0]
