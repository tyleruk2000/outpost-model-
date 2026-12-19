"""The document assistant uses real saved GPT tokens and preserves its evidence."""
import hashlib
import json

import pytest

from modellab.errors import LabError
from modellab.knowledge.generation_types import GenerationSettings, NativeModel
from modellab.knowledge.native import native_preview, native_generate
from modellab.knowledge.prompts import assemble_text, marker_check
from modellab.training.runs import RunStore
from test_model_targets import make_run, source


def test_source_segments_reconstruct_the_exact_submitted_text():
    text, segments = assemble_text("How many servers?", [{"id": "a" * 32, "text": "Falcon has 3 servers."}])
    assert "Falcon has 3 servers." in text and "How many servers?" in text
    assert "".join(text[item["start"]:item["end"]] for item in segments) == text
    assert [s["chunk_id"] for s in segments if s["kind"] == "passage"] == ["a" * 32]
    assert marker_check("Three [1], never [4].", ["a" * 32]) == {
        "valid": [{"marker": 1, "chunk_id": "a" * 32}], "unknown": [4],
        "meaning": "Markers link to supplied text; they do not prove that it supports the answer.",
    }


@pytest.mark.parametrize("byte_pair", [False, True])
def test_first_window_decodes_the_actual_suffix_including_unknowns_and_split_bytes(byte_pair):
    from modellab.knowledge.native import _arm
    from modellab.tokenisers.bpe import BPETokeniser
    from modellab.tokenisers.char import CharTokeniser
    from modellab.tokenisers.store import ReadyTokeniser
    question = "Why 🪶?"
    text, _ = assemble_text(question, [])
    tokeniser = BPETokeniser([]) if byte_pair else CharTokeniser.train(text.replace("🪶", ""))
    ready = ReadyTokeniser("a" * 12, b"", "b" * 64, tokeniser)
    # The byte encoder starts inside the feather's four-byte encoding.
    cut = len(text[:text.index("🪶")].encode("utf-8")) + 1 if byte_pair else text.index("🪶")
    ids = tokeniser.encode(text)
    arm = _arm("without_passages", question, [], ready, len(ids) - cut, 1, "take_suffix")
    assert arm["first_window_decoded_input"] == tokeniser.decode(ids[cut:])
    assert arm["first_window_decoded_input"].startswith("�")
    assert arm["text"] == text
    assert arm["context"]["omitted_input_tokens"] == cut


@pytest.fixture(scope="module")
def native_case(tmp_path_factory):
    from conftest import running_lab
    folder = tmp_path_factory.mktemp("knowledge-native")
    with running_lab(folder) as lab:
        text = ("Falcon has 3 servers. How many servers? Use references if present. "
                "Say when unknown. Cite [1]. Q: A: abcdefghijklmnopqrstuvwxyz\n") * 50
        run, *_ = make_run(lab, texts=(text, text), private=True,
                           config={"block_size": 256, "batch_size": 2, "n_embd": 16})
        pin = source(lab, run, 3)
    return folder, NativeModel(kind="native", run_id=run, step=3, expected_revision=pin["expected_revision"])


def test_native_receipt_matches_actual_tokens_and_keeps_weights_unchanged(native_case):
    folder, model = native_case
    path = RunStore(folder).checkpoint_path(model.run_id, model.step)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    chunks = [{"id": "a" * 32, "text": "Falcon has 3 servers."}]
    settings = GenerationSettings(max_new_tokens=8, temperature=0.0)
    preview = native_preview(folder, model, "How many servers?", chunks, settings,
                             "require_fit", True, "with_without")
    evidence = preview["arms"][1]
    assert evidence["included_chunk_ids"] == ["a" * 32]
    assert evidence["context"]["input_tokens"] + 8 <= 256
    assert "Falcon has 3 servers." in evidence["text"]
    pieces = []
    result = native_generate(folder, model, "How many servers?", chunks, settings,
                             "require_fit", True, "with_without", preview["digest"],
                             on_piece=lambda name, event: pieces.append((name, event)))
    assert result["preview"] == preview
    assert [arm["name"] for arm in result["arms"]] == ["without_passages", "with_passages"]
    for arm in result["arms"]:
        assert arm["state"] == "complete" and arm["done_reason"] == "length"
        assert len(arm["output_ids"]) == len(arm["events"]) == 8
        assert arm["output"] == arm["events"][-1]["output_so_far"]
        assert all(event["omitted_prompt_tokens"] == 0 for event in arm["events"])
        assert all(0 <= c["prob"] <= 1 for event in arm["events"] for c in event["candidates"])
    assert len(pieces) == 16
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_no_evidence_is_not_a_fake_rag_comparison(native_case):
    folder, model = native_case
    with pytest.raises(LabError, match="passage"):
        native_preview(folder, model, "Servers?", [], GenerationSettings(max_new_tokens=8),
                       "require_fit", True, "with_without")
    preview = native_preview(folder, model, "Servers?", [], GenerationSettings(max_new_tokens=8),
                             "require_fit", True, "model_only")
    assert len(preview["arms"]) == 1


def test_strict_fit_lists_omissions_and_refuses_all_omitted(native_case):
    folder, model = native_case
    with pytest.raises(LabError, match="fit"):
        native_preview(folder, model, "Servers?", [{"id": "b" * 32, "text": "x" * 400}],
                       GenerationSettings(max_new_tokens=8), "require_fit", True, "with_without")
    with pytest.raises(LabError, match="complete passage"):
        native_preview(folder, model, "Servers?", [{"id": "b" * 32, "text": "x" * 400}],
                       GenerationSettings(max_new_tokens=8), "take_suffix", True, "with_without")
    preview = native_preview(folder, model, "Servers?", [
        {"id": "b" * 32, "text": "x" * 400}, {"id": "a" * 32, "text": "Falcon has 3 servers."}],
        GenerationSettings(max_new_tokens=8), "take_suffix", True, "with_without")
    evidence = preview["arms"][1]
    assert evidence["context"]["omitted_input_tokens"] > 0
    assert evidence["first_window_chunk_ids"] == ["a" * 32]
    assert evidence["passage_windows"][0]["first_window"] == "partial"
    assert len(evidence["ids"]) > 256  # original input preserved


def test_changed_preview_or_private_confirmation_fails_before_tokens(native_case):
    folder, model = native_case
    pieces = []
    with pytest.raises(LabError) as error:
        native_preview(folder, model, "Servers?", [], GenerationSettings(max_new_tokens=1),
                       "require_fit", False, "model_only")
    assert error.value.code == "private_training_data"
    with pytest.raises(LabError) as error:
        native_generate(folder, model, "Servers?", [], GenerationSettings(max_new_tokens=1),
                        "require_fit", True, "model_only", "0" * 64,
                        on_piece=lambda *event: pieces.append(event))
    assert error.value.code == "knowledge_prompt_changed" and not pieces


def test_cancellation_keeps_original_partial_evidence_in_callback(native_case):
    folder, model = native_case
    settings = GenerationSettings(max_new_tokens=8)
    preview = native_preview(folder, model, "Servers?", [], settings, "require_fit", True, "model_only")
    pieces = []
    def stop():
        if len(pieces) >= 2:
            raise LabError("knowledge_cancelled", "Stopped.")
    with pytest.raises(LabError) as error:
        native_generate(folder, model, "Servers?", [], settings, "require_fit", True, "model_only",
                        preview["digest"], check_stop=stop,
                        on_piece=lambda name, event: pieces.append(event))
    assert error.value.code == "knowledge_cancelled" and len(pieces) == 2
    assert pieces[-1]["output_so_far"]


def test_completed_first_arm_survives_second_arm_cancellation(native_case):
    folder, model = native_case
    settings = GenerationSettings(max_new_tokens=2)
    chunks = [{"id": "a" * 32, "text": "Falcon has 3 servers."}]
    preview = native_preview(folder, model, "Servers?", chunks, settings, "require_fit", True, "with_without")
    completed = []
    def stop():
        if completed:
            raise LabError("test_stopped", "Stopped after first arm.")
    with pytest.raises(LabError):
        native_generate(folder, model, "Servers?", chunks, settings, "require_fit", True, "with_without",
                        preview["digest"], check_stop=stop, on_arm=completed.append)
    assert len(completed) == 1
    assert completed[0]["state"] == "complete" and len(completed[0]["output_ids"]) == 2


def test_markers_for_wholly_hidden_passages_are_explicitly_unavailable(native_case):
    from modellab.knowledge.native import native_markers
    folder, model = native_case
    chunks = [{"id": "a" * 32, "text": "First source."}, {"id": "b" * 32, "text": "x" * 400},
              {"id": "c" * 32, "text": "Falcon has 3 servers."}]
    preview = native_preview(folder, model, "Servers?", chunks, GenerationSettings(max_new_tokens=2),
                             "take_suffix", True, "with_without")
    markers = native_markers("First [1], middle [2], final [3].", preview["arms"][1])
    assert [item["marker"] for item in markers["valid"]] == [2, 3]
    assert markers["omitted"] == [{"marker": 1, "chunk_id": "a" * 32, "first_window": "omitted"}]
    assert markers["valid"][0]["first_window"] == "partial"


def test_the_default_reply_budget_shrinks_to_fit_the_work_limit_and_says_so(native_case, monkeypatch):
    # A Tiny run with a 128-token context gets a default of 32 reply tokens, which with
    # two arms can pass the 600 million multiply-add limit; the default now fits it.
    from modellab.knowledge import native
    folder, model = native_case
    monkeypatch.setattr(native, "forward_macs", lambda build, window: 10_000_000)
    preview = native_preview(folder, model, "Servers?", [], GenerationSettings(), "require_fit", True, "model_only")
    # 256 context -> a default of 64; 64 x 10 million passes 600 million, 60 fits.
    assert preview["generation"]["max_new_tokens"] == 60
    assert preview["output_lowered_from"] == 64
    assert preview["estimated_multiply_adds"] <= native.MAX_WORK_MACS
    unchanged = native_preview(folder, model, "Servers?", [], GenerationSettings(max_new_tokens=8), "require_fit", True, "model_only")
    assert unchanged["output_lowered_from"] is None
    with pytest.raises(LabError, match="600 million"):
        native_preview(folder, model, "Servers?", [], GenerationSettings(max_new_tokens=64), "require_fit", True, "model_only")


def test_a_default_policy_that_cannot_fit_keeps_the_newest_tokens_and_says_so(native_case, monkeypatch):
    # A small-context lab GPT refuses Keep input through output when the question, labels
    # and reply do not fit. Left at its default, the policy falls back to Keep newest tokens
    # when full, and the preview records both what was asked for and what was used.
    from modellab.knowledge import native
    folder, model = native_case
    # The work limit is checked elsewhere; here a long reply only has to overflow 256 tokens.
    monkeypatch.setattr(native, "forward_macs", lambda build, window: 1)
    chunks = [{"id": "a" * 32, "text": "Falcon has 3 servers."}]
    settings = GenerationSettings(max_new_tokens=200)
    with pytest.raises(LabError, match="do not fit"):
        native_preview(folder, model, "Servers?", chunks, settings, "require_fit", True, "with_without")
    preview = native_preview(folder, model, "Servers?", chunks, settings, "require_fit", True, "with_without",
                             policy_fallback=True)
    assert preview["window_policy"] == "take_suffix"
    assert preview["window_policy_changed_from"] == "require_fit"
    assert [arm["context"]["window_policy"] for arm in preview["arms"]] == ["take_suffix", "take_suffix"]
    result = native_generate(folder, model, "Servers?", chunks, GenerationSettings(max_new_tokens=200), "require_fit",
                             True, "with_without", preview["digest"], policy_fallback=True)
    assert result["preview"] == preview
    fits = native_preview(folder, model, "Servers?", chunks, GenerationSettings(max_new_tokens=8), "require_fit", True,
                          "with_without", policy_fallback=True)
    assert fits["window_policy"] == "require_fit"
    assert fits["window_policy_changed_from"] is None


def test_a_default_policy_falls_back_when_only_the_passages_do_not_fit_with_the_reply(native_case):
    # The question and reply fit, but no chosen passage fits with them. Left at its default the
    # policy keeps the newest tokens, where the passage lies wholly inside the first window.
    folder, model = native_case
    chunks = [{"id": "a" * 32, "text": "Falcon has 3 servers. " * 7}]
    with pytest.raises(LabError) as refused:
        native_preview(folder, model, "Servers?", chunks, GenerationSettings(), "require_fit", True, "with_without")
    assert refused.value.code == "knowledge_no_evidence_fits"
    preview = native_preview(folder, model, "Servers?", chunks, GenerationSettings(), "require_fit", True, "with_without",
                             policy_fallback=True)
    assert (preview["window_policy"], preview["window_policy_changed_from"]) == ("take_suffix", "require_fit")
    without, rag = preview["arms"]
    # Without passages the input and reply would have fitted; the passage is what did not.
    assert without["context"]["input_tokens"] + without["context"]["output_budget"] <= without["context"]["capacity"]
    assert rag["first_window_chunk_ids"] == ["a" * 32]


def test_a_default_policy_whose_fallback_still_cannot_fit_says_both_were_tried(native_case):
    # A passage longer than the window fits neither policy. The refusal says that Keep input
    # through output did not fit and that Keep newest tokens when full was tried, because the
    # person never chose the second policy and would otherwise read about a window it does not show.
    folder, model = native_case
    chunks = [{"id": "a" * 32, "text": "Falcon has 3 servers. " * 14}]
    with pytest.raises(LabError) as refused:
        native_preview(folder, model, "Servers?", chunks, GenerationSettings(), "require_fit", True, "with_without",
                       policy_fallback=True)
    assert refused.value.code == "knowledge_evidence_outside_window"
    assert refused.value.message.startswith(
        "Keep input through output could not fit, so the lab tried Keep newest tokens when full. No complete passage fits")
    with pytest.raises(LabError) as chosen:
        native_preview(folder, model, "Servers?", chunks, GenerationSettings(), "take_suffix", True, "with_without")
    assert chosen.value.message.startswith("No complete passage fits")


def test_a_lowered_default_fits_even_where_the_estimate_is_not_monotonic(native_case, monkeypatch):
    # With Keep input through output, a smaller reply leaves room for a passage that a
    # larger one pushes out, so the estimate does not grow steadily with the budget:
    # here 63 fits, 62 down to 46 do not (the long passage is back in) and 45 fits
    # again. The halving search finds a budget that fits, not always the largest, so
    # the page must not call it the most that fits. It is at least 1, within the
    # limit, and the budget the arms were built with.
    from modellab.knowledge import native
    folder, model = native_case
    small = {"id": "a" * 32, "text": "Falcon has 3 servers."}
    big = {"id": "b" * 32, "text": "x" * 94}
    monkeypatch.setattr(native, "forward_macs", lambda build, window: window)

    def preview_at(output):
        return native_preview(folder, model, "Servers?", [small, big], GenerationSettings(max_new_tokens=output),
                              "require_fit", True, "with_without")

    limit = preview_at(63)["estimated_multiply_adds"]
    assert preview_at(63)["arms"][1]["included_chunk_ids"] == [small["id"]]
    assert big["id"] in preview_at(62)["arms"][1]["included_chunk_ids"]
    assert preview_at(62)["estimated_multiply_adds"] > limit < preview_at(64)["estimated_multiply_adds"]
    monkeypatch.setattr(native, "MAX_WORK_MACS", limit)
    preview = native_preview(folder, model, "Servers?", [small, big], GenerationSettings(), "require_fit", True, "with_without")
    chosen = preview["generation"]["max_new_tokens"]
    assert preview["output_lowered_from"] == 64 and 1 <= chosen < 64
    assert preview["estimated_multiply_adds"] <= limit
    assert all(arm["context"]["output_budget"] == chosen for arm in preview["arms"])
    assert preview == preview_at(chosen) | {"output_lowered_from": 64, "digest": preview["digest"]}
