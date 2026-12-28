"""The real benches Speed, size and quality shows as its recorded example (lab-4gh.9, phase 6).

`web/src/features/edge/edgeEvidence.json` is written by `scripts/record_edge_evidence.py`
through a running lab's own routes; nothing here remakes it (that takes a trained Small
GPT and minutes of benching). These tests check that the file says what it was made from
and under what load, that it was made with the lab's own bench settings, and that it names
no folder on the machine that made it.
"""

import importlib.util
import json
import re
from datetime import date
from pathlib import Path

import pytest

from modellab.edge import bench, variants
from modellab.model.gpt import PRESETS

REPO = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = REPO / "web" / "src" / "features" / "edge" / "edgeEvidence.json"
TEXT = EVIDENCE_PATH.read_text()
EVIDENCE = json.loads(TEXT)


def _writer():
    spec = importlib.util.spec_from_file_location("record_edge_evidence", REPO / "scripts" / "record_edge_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(value):
    return isinstance(value, list) and len(value) == 3 and all(isinstance(n, (int, float)) and n >= 0 for n in value)


def test_the_evidence_names_no_folder_on_the_machine_that_made_it():
    for marker in ("/Users/", "/private/", "/home/", "/var/folders/", "/tmp/"):
        assert marker not in TEXT, marker


def test_the_writer_refuses_to_write_a_machine_path():
    writer = _writer()
    with pytest.raises(SystemExit, match="names a folder"):
        writer.check_no_paths({"benches": [{"note": "saved in /Users/someone/data"}]})
    writer.check_no_paths({"benches": [{"file": "f32.safetensors"}]})


def test_the_writer_refuses_the_owners_ports(monkeypatch):
    writer = _writer()
    for port in ("8321", "8399"):
        monkeypatch.setattr("sys.argv", ["record_edge_evidence.py", "--lab", f"http://127.0.0.1:{port}"])
        with pytest.raises(SystemExit, match="owner's lab"):
            writer.main()


def test_the_writer_trains_tiny_small_and_medium_and_benches_small_first_with_the_others_beside_it():
    """The design's acceptance list names Tiny, Small and Medium for the size comparison; the
    bench follows Small (its variants and timing) and measures the others' 32-bit files and
    shared-window losses beside it, at most `bench.MAX_RUNS` runs."""
    writer = _writer()
    assert writer.PRESETS == ("tiny", "small", "medium")
    assert writer.presets("tiny,small") == ("tiny", "small")
    assert writer.presets("medium,tiny,small") == ("tiny", "small", "medium")
    for wrong in ("small", "tiny,medium", "tiny,small,large", ""):
        with pytest.raises(SystemExit):
            writer.presets(wrong)
    runs = {preset: {"run_id": f"r-{preset}"} for preset in ("tiny", "small", "medium")}
    assert writer.cpu_runs(runs) == ["r-small", "r-tiny", "r-medium"]
    assert writer.cpu_runs({k: runs[k] for k in ("tiny", "small")}) == ["r-small", "r-tiny"]
    assert len(writer.cpu_runs(runs)) <= bench.MAX_RUNS


def test_it_says_when_where_and_under_what_load_it_was_recorded():
    assert EVIDENCE["version"] == 1
    recorded_on = date.fromisoformat(EVIDENCE["recorded_on"])
    machine = EVIDENCE["machine"]
    assert machine["label"] and machine["platform"] and machine["machine"] and machine["python"] and machine["torch"]
    assert EVIDENCE["benches"], "no bench recorded"
    for entry in EVIDENCE["benches"]:
        assert _load(entry["load_before"]) and _load(entry["load_after"])
        record = entry["bench"]
        assert date.fromisoformat(record["made_at"][:10]) == recorded_on
        assert _load(record["conditions"]["load_before"]) and _load(record["conditions"]["load_after"])
        assert record["conditions"]["torch"] == machine["torch"] and record["conditions"]["python"] == machine["python"]
        for variant in record["variants"]:
            for repetition in (variant.get("timing") or {}).get("repetitions") or []:
                assert _load(repetition["load_before"]) and _load(repetition["load_after"])


def test_it_was_made_with_the_labs_own_settings_from_its_own_trained_runs():
    runs = {row["run_id"]: row for row in EVIDENCE["training"]}
    assert {row["preset"] for row in runs.values()} == {"tiny", "small", "medium"}  # the design's acceptance list
    for row in runs.values():
        shape = {key: row["config"][key] for key in PRESETS[row["preset"]]}
        assert shape == PRESETS[row["preset"]]
        assert row["last_evaluation"]["step"] == row["config"]["steps"]
    by_preset = {row["preset"]: row["run_id"] for row in runs.values()}
    cpu = next(entry for entry in EVIDENCE["benches"] if entry["device"] == "cpu")
    assert [run["run_id"] for run in cpu["bench"]["runs"]] == [by_preset["small"], by_preset["tiny"], by_preset["medium"]]
    for entry in EVIDENCE["benches"]:
        settings = entry["bench"]["settings"]
        assert entry["request"]["threads"] == settings["threads"] == 1 and settings["device"] == entry["device"]
        assert settings["repetitions"] == bench.REPETITIONS and settings["warm_replies"] == bench.WARM_REPLIES
        assert settings["max_new_tokens"] == bench.MAX_NEW_TOKENS and settings["temperature"] == 0
        assert [variant["id"] for variant in entry["bench"]["variants"]] == [variant.id for variant in variants.VARIANTS]
        assert entry["bench"]["runs"][0]["run_id"] in EVIDENCE["vocab"]


def test_the_ollama_reference_if_present_is_labelled_and_local():
    reference = EVIDENCE["ollama"]
    if reference is None:
        pytest.skip("No Ollama reference was recorded with this evidence.")
    assert _load(reference["load_before"]) and _load(reference["load_after"])
    assert reference["reply"]["model"] == reference["request"]["model"]
    assert re.fullmatch(r"[a-z0-9.\-]+:[a-z0-9.\-]+", reference["request"]["model"])


# ---------------------------------------------------------------- review of phase 6 (28 December 2026)

GUIDE = (REPO / "docs" / "real-world" / "edge-inference.md").read_text()


def _section(heading: str) -> str:
    start = GUIDE.index(heading)
    return " ".join(GUIDE[start:GUIDE.index("\n## ", start + 1)].split())


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _variant(entry, variant_id):
    return next(variant for variant in entry["bench"]["variants"] if variant["id"] == variant_id)


def _load_range(entry):
    """As the screen works it out (`recordedEvidence.ts` `loadRange`): the bench's and every repetition's."""
    values = [entry["load_before"][0], entry["load_after"][0]]
    for variant in entry["bench"]["variants"]:
        for row in (variant.get("timing") or {}).get("repetitions") or []:
            values += [row["load_before"][0], row["load_after"][0]]
    return min(values), max(values)


def _short(value):
    """1.2e-8, as the guide writes it (Python writes 1.2e-08)."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _ms(value):
    return f"{value:,.0f} ms" if value >= 100 else f"{value:.3g} ms"


def test_the_guides_recorded_figures_are_the_evidences():
    """Every figure in the guide's "Recorded on the owner's Mac" section, worked out again from
    edgeEvidence.json (and the worked-out sizes from the lab's own code), so a remade record
    or a changed figure cannot leave the guide behind."""
    from modellab.edge import quality as quality_module
    from modellab.model.gpt import GPTConfig

    text = _section("## Recorded on the owner's Mac")
    machine = EVIDENCE["machine"]
    assert f"Python {machine['python']}, PyTorch {machine['torch']}" in text
    assert f"{machine['cpu_count']} processor cores" in text
    assert date.fromisoformat(EVIDENCE["recorded_on"]).strftime("%-d %B %Y") in text.split(" With ")[0]
    cpu, mps = (next(entry for entry in EVIDENCE["benches"] if entry["device"] == device) for device in ("cpu", "mps"))
    small = cpu["bench"]["runs"][0]
    assert f"{small['parameters']:,} parameters, vocabulary {small['architecture']['vocab_size']} tokens" in text
    assert {row["config"]["steps"] for row in EVIDENCE["training"]} == {500} and "trained for 500 updates" in text
    settings = cpu["bench"]["settings"]
    assert f"{settings['repetitions']} new processes and {settings['warm_replies']} warm replies a variant" in text
    for entry, device in ((cpu, "CPU"), (mps, "MPS")):
        low, high = _load_range(entry)
        assert f"between {low} and {high} during the {device} bench" in text, device

    # The table: file sizes, losses, agreement and the first difference of the greedy reply.
    quality = cpu["bench"]["quality"][small["run_id"]]["variants"]
    names = {"f32": "32-bit", "f16": "F16", "bf16": "BF16", "int8-storage": "8-bit storage",
             "int4-storage": "4-bit storage", "int8-dynamic": "8-bit compute"}
    for variant_id, name in names.items():
        row = quality[variant_id]
        reply = ("the reference" if variant_id == "f32" else "the same" if row.get("first_difference") is None
                 else f"first differs at token {row['first_difference']} (from 0)")
        agreement = f"{row['top_token_agreement']:.6g}"
        expected = (f"| {name} | {_variant(cpu, variant_id)['file_bytes']:,} bytes | {row['held_back_loss']:.5f} | "
                    f"{agreement} | {reply} |")
        assert expected in text, expected

    # The ladder and the later tokens of the 32-bit variant, on the CPU and on MPS.
    for entry, figures in ((cpu, ("a median of {new} ({low} to {high} over 3 processes)", "{first} to build the model",
                                  "{warm} for a warm first token", "a median of {rate} a second, from {rate_low} to "
                                  "{rate_high} over the 15 warm replies")),
                           (mps, ("the new process took a median of {new}", "building and the first token {first}",
                                  "a warm first token {warm}", "a median of {rate} a second ({rate_low} to {rate_high} "
                                  "over 15 replies)"))):
        rows = _variant(entry, "f32")["timing"]["repetitions"]
        warm = [reply for row in rows for reply in row["warm"]]
        assert len(rows) == 3 and len(warm) == 15 and {reply["tokens"] for reply in warm} == {64}
        news = [row["new_process_ms"] for row in rows]
        rates = [reply["later_tokens_per_second"] for reply in warm]
        values = {"new": _ms(_median(news)), "low": f"{min(news):,.0f}", "high": f"{max(news):,.0f}",
                  "first": _ms(_median([row["model_built_ms"] + row["first_token_ms"] for row in rows])),
                  "warm": _ms(_median([reply["first_token_ms"] for reply in warm])),
                  "rate": f"{_median(rates):,.0f}", "rate_low": f"{min(rates):,.0f}", "rate_high": f"{max(rates):,.0f}"}
        for figure in figures:
            assert figure.format(**values) in text, (entry["device"], figure.format(**values))
    assert "not timed on MPS" in text and "unavailable" in _variant(mps, "int8-dynamic")["timing"]
    cpu_rates = {variant_id: _median([reply["later_tokens_per_second"] for row in _variant(cpu, variant_id)["timing"]
                                      ["repetitions"] for reply in row["warm"]]) for variant_id in ("f32", "f16")}
    faster, slower = ("16-bit (F16)", "32-bit") if cpu_rates["f16"] > cpu_rates["f32"] else ("32-bit", "16-bit (F16)")
    assert f"on this record {faster} made more later tokens a second than {slower}" in text

    # The recorded check against the run's own validation loss, under the bound the lab uses now.
    check = cpu["bench"]["quality"][small["run_id"]]["recorded_check"]
    assert f"by {_short(check['difference'])}" in text and f"({_short(check['tolerance'])})" in text
    # The lab gives PyTorch half the cores (`config.py`); the record does not hold the run's threads.
    assert f"trained at {machine['cpu_count'] // 2} threads" in text
    assert f"({_short(quality_module.THREAD_TOLERANCE * check['recorded_validation_loss'])} at this loss)" in text
    assert check["difference"] <= quality_module.THREAD_TOLERANCE * check["recorded_validation_loss"]
    assert check["tolerance"] == pytest.approx(quality_module.THREAD_TOLERANCE * check["recorded_validation_loss"])
    assert "four rounding steps" not in text and "that day allowed" not in text  # the old bound is gone

    # The size comparison on shared windows: each size's parameters, 32-bit file and loss.
    rows = {row["run_id"]: row for row in cpu["bench"]["size_comparison"]["runs"]}
    by_preset = {row["preset"]: row["run_id"] for row in EVIDENCE["training"]}
    for preset in ("tiny", "small", "medium"):
        row = rows[by_preset[preset]]
        expected = (f"{preset.capitalize()} GPT's, {row['shared_windows_loss']:.5f} ({row['parameters']:,} parameters, "
                    f"a {row['file_bytes']:,}-byte 32-bit file)")
        assert expected in text, expected
    losses = [rows[by_preset[preset]]["shared_windows_loss"] for preset in ("tiny", "small", "medium")]
    assert losses == sorted(losses) and "each larger model's loss was higher" in text
    medium = next(row for row in EVIDENCE["training"] if row["preset"] == "medium")["last_evaluation"]
    assert f"training loss at its last evaluation was {medium['train_loss']:.3f} against a validation loss of " \
           f"{medium['val_loss']:.3f}" in text

    # The Ollama reference: Ollama's own figures, with the load beside them.
    ollama = EVIDENCE["ollama"]
    metrics, details = ollama["reply"]["metrics"], ollama["reply"]["details"]
    assert f"(load {ollama['load_before'][0]} before, {ollama['load_after'][0]} after)" in text
    assert f"load time of {metrics['load_duration'] / 1e9:.3g} s" in text
    assert f"{metrics['eval_count']} tokens in {metrics['eval_duration'] / 1e9:.3g} s" in text
    assert f"`parameter_size` {details['parameter_size']}" in text and details["quantization_level"] in text
    assert ollama["reply"]["loaded_before"] is False and "did not list it as loaded" in text
    assert round(float(details["parameter_size"].rstrip("M")) * 1e6 / small["parameters"], -2) == 900
    assert "not a speed comparison" in text

    # The worked-out sizes earlier in the guide are the recorded Small GPT's, from the lab's own code.
    architecture = {key: value for key, value in small["architecture"].items()}
    config = GPTConfig(dropout=0.0, **architecture)
    worked = " ".join(GUIDE[GUIDE.index("For a Small GPT (4 layers"):GUIDE.index("The run's own saved file")].split())
    assert f"{small['parameters']:,} parameters" in worked and f"with the {config.vocab_size} tokens" in worked
    for variant_id, rule in (("f32", "4 ×"), ("f16", "2 ×"), ("int8-storage", None), ("int4-storage", None)):
        bytes_ = variants.worked_out_bytes(config, variant_id)
        assert bytes_ == _variant(cpu, variant_id)["worked_out_bytes"], variant_id
        assert f"| {bytes_:,} |" in worked, variant_id
        if rule:
            assert f"{rule} {small['parameters']:,}" in worked


def test_the_guide_says_what_the_size_comparisons_runs_were_and_keeps_the_first_records_speeds():
    """Review of the second record: the losses rising with size are these short runs on one
    small sample (the data, the passes over it and each run's training against validation
    loss, from the evidence), and the 32-bit and F16 speeds of both records that day are kept,
    since their reversal is the lesson that one busy run ranks nothing."""
    text = _section("## Recorded on the owner's Mac")
    runs = {row["preset"]: row for row in EVIDENCE["training"]}
    plans = {preset: row["config"]["trained_on"]["sampling_plan"] for preset, row in runs.items()}
    splits = {preset: row["config"]["input_evidence"]["splits"] for preset, row in runs.items()}
    assert len({plan["train_tokens"] for plan in plans.values()}) == 1
    assert len({split["val"]["tokens"] for split in splits.values()}) == 1
    assert f"the same {plans['small']['train_tokens']:,} training tokens" in text
    assert f"with {splits['small']['val']['tokens']:,} held back" in text
    assert (f"the Tiny GPT went over the training text about {round(plans['tiny']['epochs'])} times, the Small GPT "
            f"about {round(plans['small']['epochs'])} and the Medium GPT about {round(plans['medium']['epochs'])}") in text
    for preset in ("tiny", "small"):
        last = runs[preset]["last_evaluation"]
        assert f"the {preset.capitalize()} GPT's {last['train_loss']:.3f} against {last['val_loss']:.3f}" in text
    assert "says nothing about larger models in general" in text
    # The first record (main at e399f7f9, made at 09:04 UTC): pinned, since the file now holds the second.
    assert ("In that first record (the CPU bench at a load of 51.18 to 65.48), 32-bit made a median of 768 later "
            "tokens a second (163 to 1,709 over 15 warm replies) and F16 1,472 (139 to 1,752)") in text
    cpu = next(entry for entry in EVIDENCE["benches"] if entry["device"] == "cpu")
    found = {}
    for variant_id in ("f32", "f16"):
        rates = [reply["later_tokens_per_second"] for row in _variant(cpu, variant_id)["timing"]["repetitions"]
                 for reply in row["warm"]]
        found[variant_id] = f"{_median(rates):,.0f} ({min(rates):,.0f} to {max(rates):,.0f})"
    assert f"in this one, 32-bit made {found['f32']} and F16 {found['f16']}" in text
