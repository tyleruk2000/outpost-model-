"""The commands shown beside an export for an upload by hand (lab-4gh.10, part 3).

Every command is one of Cloudflare's own examples from the dated record, with only the
export's own values put in; the lab runs none of them."""
import json
from pathlib import Path
import socket

import pytest

from modellab.remote_run import by_hand, plan, rules
from test_remote_run_export_routes import PATH, eligible  # noqa: F401 (a fixture)

FIXTURES = Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "remoteRun" / "fixtures"
REPORT = json.loads((FIXTURES / "export-report.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def test_every_fixed_word_of_every_command_is_in_the_quotations_it_names():
    loaded = rules.load()
    for tool, does, template, facts in by_hand.COMMANDS:
        quotes = "\n".join(loaded.fact(fact)["quote"] for fact in facts)
        for part in by_hand.fixed_parts(template):
            assert part in quotes, (tool, does, part)


def test_the_lab_fills_in_only_the_model_the_name_and_the_files():
    shown = by_hand.commands(REPORT, rules.load())
    name = plan.finetune_name(REPORT)
    assert shown["finetune_name"] == name and shown["model_id"] == "@cf/mistral/mistral-7b-instruct-v0.2-lora"
    assert [group["tool"] for group in shown["groups"]] == ["cf", "wrangler", "curl"]
    texts = [command["text"] for group in shown["groups"] for command in group["commands"]]
    assert not any("«" in text for text in texts)
    wrangler = next(group for group in shown["groups"] if group["tool"] == "wrangler")["commands"][0]["text"]
    assert wrangler == f"npx wrangler ai finetune create @cf/mistral/mistral-7b-instruct-v0.2-lora {name} ."
    creates = [text for text in texts if "finetunes create" in text or "--request POST" in text]
    body = json.dumps({"model": "@cf/mistral/mistral-7b-instruct-v0.2-lora", "name": name})
    assert len(creates) == 2 and all(f"'{body}'" in text for text in creates)
    uploads = [text for text in texts if "file_name=" in text]
    assert [text.endswith(f"-F 'file=@./{file}'") for text, file in
            zip(uploads, ("adapter_config.json", "adapter_model.safetensors"))] == [True, True]


def test_no_command_holds_a_secret_or_a_path_on_this_computer():
    """The account ID and token stay Cloudflare's placeholders: the lab never holds the token."""
    texts = "\n".join(command["text"] for group in by_hand.commands(REPORT, rules.load())["groups"]
                      for command in group["commands"])
    assert "$CLOUDFLARE_API_TOKEN" in texts and "{API_TOKEN}" in texts and "<FINETUNE_ID>" in texts
    for word in ("/Users/", "/home/", "/private/", REPORT["folder"]):
        assert word not in texts


def test_the_web_fixture_is_what_the_lab_shows_for_the_fixture_export():
    fixture = json.loads((FIXTURES / "export-by-hand.json").read_text(encoding="utf-8"))
    assert by_hand.commands(REPORT, rules.load()) == fixture


def test_the_exports_route_shows_each_export_s_commands_and_connects_nowhere(lab, eligible):  # noqa: F811
    report = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12}).json()
    listed = lab.client.get(PATH).json()["exports"]
    assert len(listed) == 1
    assert listed[0]["by_hand"] == by_hand.commands(report, rules.load())
    assert listed[0]["by_hand"]["finetune_name"] == plan.finetune_name(report)


def test_the_commands_say_what_they_cost_and_need_in_cloudflare_s_words():
    """What an upload by hand costs and needs is quoted beside the commands: free while the feature
    is in beta, a limit on adapters per account, a token with Workers AI: Edit and the account's ID."""
    loaded = rules.load()
    shown = by_hand.commands(REPORT, loaded)
    assert shown["facts"] == ["lora_beta_free", "lora_adapter_count"]
    curl = next(group for group in shown["groups"] if group["tool"] == "curl")
    assert {"rest_token_edit", "rest_account_id"} <= set(curl["facts"])
    for fact in [*shown["facts"], *curl["facts"]]:
        assert loaded.fact(fact)["quote"]
