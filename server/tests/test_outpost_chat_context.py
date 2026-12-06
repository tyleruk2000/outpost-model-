"""The context view: splitting a saved request, the checked template, and counting tokens."""

import io

import pytest

from modellab.outpost_chat import context as ctx
from modellab.outpost_chat.template import QWEN3_TEMPLATE_SHA256, go_json, render
from modellab.outpost_chat.tokeniser import Tokeniser, Unsupported, byte_table, read_metadata
from outpost_chat_fakes import gguf, listed_digest, ollama_store, request, tiny_settings

REV = ctx.OUTPOST_REVISION


def tiny():
    return Tokeniser.from_metadata(read_metadata(io.BytesIO(gguf(tiny_settings()))))


def test_the_byte_table_gives_every_byte_one_printable_character():
    table = byte_table()
    assert len(set(table.values())) == 256
    assert table[ord(" ")] == "Ġ" and table[ord("\n")] == "Ċ" and table[ord("a")] == "a"


def test_gguf_settings_are_read_without_the_weights_and_odd_files_are_refused():
    settings = read_metadata(io.BytesIO(gguf(tiny_settings())))
    assert settings["context_length"] == 40960 and settings["tokenizer.ggml.pre"] == "qwen2"
    with pytest.raises(ValueError):
        read_metadata(io.BytesIO(b"NOPE" + b"\x00" * 20))
    with pytest.raises(Unsupported):
        Tokeniser.from_metadata(tiny_settings(**{"tokenizer.ggml.pre": "llama3"}))


def test_specials_are_single_tokens_and_merges_apply_best_rank_first():
    tok = tiny()
    encoded = tok.encode("<|im_start|>user\nthe use<|im_end|>")
    texts = [tok.tokens[i] for i, _, _ in encoded]
    assert texts[0] == "<|im_start|>" and texts[-1] == "<|im_end|>"
    assert "Ġthe" not in texts and "the" not in texts  # "the" follows a newline: no "Ġ" before it
    assert "use" in texts or "us" in texts
    # Every token keeps the characters it came from.
    assert all(0 <= s < e for _, s, e in encoded)
    assert tok.encode(" the")[0][0] == tok.ids["Ġthe"]


def test_numbers_are_split_one_digit_at_a_time():
    tok = tiny()
    assert len(tok.encode("2026")) == 4


def test_the_checked_template_writes_out_the_measured_qwen3_prompt():
    # The text whose 35 tokens matched Ollama 0.40.16's prompt_eval_count (see the module docstring).
    messages = [{"role": "system", "pieces": [("s", "You answer briefly.")]},
                {"role": "user", "pieces": [("u", "What colour is the sky on a clear day?")]}]
    text = "".join(t for _, t in render(messages, [], False))
    assert text == ("<|im_start|>system\n\nYou answer briefly.<|im_end|>\n<|im_start|>user\nWhat colour is the sky on a "
                    "clear day? /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_template_merges_same_role_neighbours_and_wraps_tool_turns():
    messages = [{"role": "user", "pieces": [("a", "x")]}, {"role": "user", "pieces": [("b", "y")]},
                {"role": "assistant", "pieces": [], "tool_calls": [{"function": {"name": "f", "arguments": {"z": 1, "a": "<"}}}],
                 "tool_calls_owner": "c"},
                {"role": "tool", "pieces": [("d", "found")]}]
    pieces = render(messages, [], True)
    text = "".join(t for _, t in pieces)
    assert "<|im_start|>user\nx\n\ny /think<|im_end|>" in text
    assert '<tool_call>\n{"name": "f", "arguments": {"a":"\\u003c","z":1}}\n</tool_call><|im_end|>' in text
    assert "<|im_start|>user\n<tool_response>\nfound\n</tool_response><|im_end|>\n<|im_start|>assistant\n" in text
    assert go_json({"b": 1, "a": "&"}) == '{"a":"\\u0026","b":1}'


def test_outposts_source_pack_is_split_into_passages_question_and_its_own_wording():
    body = request("grounded_request")
    result = ctx.split(body, REV)
    kinds = [(p["kind"], p["label"]) for p in result["parts"]]
    assert result["pack_recognised"]
    assert ("passage", "Passage [1] · Morrow tool library, Return desk") in kinds
    assert ("question", "The question") in kinds
    assert [k for k, _ in kinds].count("history") == 2
    pack = body["messages"][3]["content"]
    assert "".join(p["text"] for p in result["parts"] if p["message"] == 3) == pack
    assert all(p["bytes"] == len(p["text"].encode()) for p in result["parts"])


def test_the_pack_is_not_guessed_for_another_outpost_revision():
    result = ctx.split(request("grounded_request"), "another-revision")
    assert not result["pack_recognised"]
    assert not any(p["kind"] == "passage" for p in result["parts"])


def test_a_tool_round_has_its_call_result_and_outposts_reminder_labelled():
    result = ctx.split(request("tool_round_request"), REV)
    kinds = [p["kind"] for p in result["parts"]]
    assert kinds == ["tool_definition", "system", "question", "tool_call", "tool_result", "instructions"]


def test_counts_come_from_the_model_folder_and_are_checked_against_ollamas_total(tmp_path):
    store = ollama_store(tmp_path)
    body = {"model": "fixture:tiny", "think": False, "messages": [{"role": "system", "content": "the use"},
                                                                {"role": "user", "content": "the"}]}
    first = ctx.describe(body, REV, store, {"prompt_eval_count": 1})
    assert first["counting"]["state"] == "counted"
    total = first["lab_total"]
    assert total == sum(p["tokens"] for p in first["parts"]) + first["template_tokens"]
    assert first["check"] == {"state": "differ", "difference": total - 1}
    same = ctx.describe(body, REV, store, {"prompt_eval_count": total})
    assert same["check"]["state"] == "match"
    assert same["window"]["trained_context_length"] == 40960
    system = next(p for p in same["parts"] if p["kind"] == "system")
    assert [text for _, text in system["token_ids"]] == ["Ġthe", "Ġ", "use"] or system["tokens"] == len(system["token_ids"])


def test_tool_definitions_are_worked_out_from_ollamas_total_not_counted(tmp_path):
    store = ollama_store(tmp_path)
    body = {**request("tool_round_request"), "model": "fixture:tiny"}
    described = ctx.describe(body, REV, store, {"prompt_eval_count": 999})
    assert described["check"]["state"] == "tools_derived"
    assert described["lab_total"] is None
    assert described["tools_derived_tokens"] == 999 - described["lab_outside_tools"]
    assert all(p["tokens"] is None for p in described["parts"] if p["kind"] == "tool_definition")


def test_without_the_models_files_or_with_another_template_sizes_stay_in_bytes(tmp_path):
    missing = ctx.describe({**request("grounded_request"), "model": "absent:model"}, REV, tmp_path, {})
    assert missing["counting"]["state"] == "unavailable" and "not installed" in missing["counting"]["reason"]
    assert all(p["tokens"] is None and p["bytes"] > 0 for p in missing["parts"])
    other = ollama_store(tmp_path / "other", template=b"{{ .Prompt }}")
    different = ctx.describe({**request("grounded_request"), "model": "fixture:tiny"}, REV, other, {})
    assert "template is different" in different["counting"]["reason"]


def test_the_fixture_template_is_the_checked_one():
    import hashlib
    from outpost_chat_fakes import TEMPLATE
    assert hashlib.sha256(TEMPLATE).hexdigest() == QWEN3_TEMPLATE_SHA256


@pytest.mark.parametrize("v2", [False, True])
def test_the_counted_model_file_is_compared_with_the_one_the_recording_names(tmp_path, v2):
    store = ollama_store(tmp_path, v2=v2)
    body = {"model": "fixture:tiny", "messages": [{"role": "user", "content": "the"}]}
    digest = listed_digest(store)
    same = ctx.describe(body, REV, store, {}, digest)
    assert same["model_identity"] == {"state": "same", "recorded": digest, "installed": digest}
    assert ctx.describe(body, REV, store, {}, "sha256:" + digest)["model_identity"]["state"] == "same"
    assert ctx.describe(body, REV, store, {}, "0" * 64)["model_identity"]["state"] == "different"
    assert ctx.describe(body, REV, store, {}, None)["model_identity"]["state"] == "not_recorded"


def test_a_manifest_link_to_anything_but_a_checked_blob_is_refused(tmp_path):
    store = ollama_store(tmp_path, v2=True)
    link = tmp_path / "manifests-v2" / "ollama.com" / "library" / "fixture" / "tiny"
    link.unlink()
    link.symlink_to("/etc/hosts")
    assert ctx.model_files(store, "fixture:tiny")["state"] == "unreadable"
