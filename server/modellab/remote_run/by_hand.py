"""The commands a person could run by hand to upload one export, as text (lab-4gh.10, part 3).

The design: beside an export, "the matching `curl` and Wrangler commands as text" for people
who want to upload by hand. The lab runs none of them and connects nowhere to make them.

**Where each comes from.** Every command is one of Cloudflare's own examples, quoted in
`workers_ai_rules.json`, with only the export's own values put in: the model's id, the
fine-tune's name (the one `plan.finetune_name` gives the lab's own deploy) and the two file
names. Each command is written as a template whose fixed parts are words of the quotations
it names (a test checks every part), so a command cannot say more than the page did. The
account ID, the token and the fine-tune's id stay as Cloudflare writes them: the lab never
holds the first two, and the third exists only after the create request. Pure: nothing here
reads a file, a token or the network.
"""
import json
import re

from . import plan
from .rules import Rules

# A part the lab fills in: «name». Cloudflare's own placeholders ({ACCOUNT_ID}, $ACCOUNT_ID,
# <FINETUNE_ID>) are fixed text of the quotation and stay as they are.
PART = re.compile(r"«([a-z_]+)»")

# (tool, what it does, template, the quotations it is made from)
COMMANDS = (
    ("cf", "Create the fine-tune", "cf ai finetunes create --body '«body»'", ("cli_create", "api_create_body")),
    ("cf", "Upload adapter_config.json", "cf ai finetunes assets create <FINETUNE_ID> --file-name adapter_config.json --file ./adapter_config.json",
     ("cli_asset_config",)),
    ("cf", "Upload adapter_model.safetensors",
     "cf ai finetunes assets create <FINETUNE_ID> --file-name adapter_model.safetensors --file ./adapter_model.safetensors",
     ("cli_asset_model",)),
    ("cf", "List the fine-tunes on the account", "cf ai finetunes list", ("cli_list",)),
    ("cf", "Delete the fine-tune", "cf ai finetunes delete <FINETUNE_ID>", ("cli_delete",)),
    ("wrangler", "Create the fine-tune and upload both files", "npx wrangler ai finetune create «model» «name» «folder»",
     ("wrangler_create",)),
    ("wrangler", "List the fine-tunes on the account", "npx wrangler ai finetune list", ("wrangler_list",)),
    ("curl", "Create the fine-tune",
     "curl \"https://api.cloudflare.com/client/v4/accounts/$ACCOUNT_ID/ai/finetunes\" \\\n\t--request POST \\\n"
     "\t--header \"Authorization: Bearer $CLOUDFLARE_API_TOKEN\" \\\n\t--json '«body»'", ("rest_create", "api_create_body")),
    *(("curl", f"Upload {name}",
       "curl -X POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/finetunes/{FINETUNE_ID}/finetune-assets/ \\\n"
       "    -H 'Authorization: Bearer {API_TOKEN}' \\\n    -H 'Content-Type: multipart/form-data' \\\n"
       f"    -F 'file_name=«{key}»' \\\n    -F 'file=@«{key}_path»'", ("rest_upload",))
      for key, name in (("config", "adapter_config.json"), ("weights", "adapter_model.safetensors"))),
    ("curl", "List the fine-tunes on the account",
     "curl \"https://api.cloudflare.com/client/v4/accounts/$ACCOUNT_ID/ai/finetunes\" \\\n\t--request GET \\\n"
     "\t--header \"Authorization: Bearer $CLOUDFLARE_API_TOKEN\"", ("rest_list",)),
)

TOOLS = {
    "cf": dict(title="Cloudflare's command-line tool, cf", facts=["cli_choice"]),
    "wrangler": dict(title="Wrangler", facts=[]),
    "curl": dict(title="curl, through the REST API", facts=["rest_upload_each", "rest_token_edit", "rest_account_id"]),
}

# What an upload by hand costs and needs, quoted before the commands (the token and account ID
# the curl group's own quotations name).
COST = ("lora_beta_free", "lora_adapter_count")

NOTES = (
    "Run them in the export's folder: each names the two files as ./adapter_config.json and "
    "./adapter_model.safetensors, and Wrangler's folder is \".\".",
    "Filled in by the lab: the model's id, the fine-tune's name (the one Deploy would use) and the file names. "
    "Left as Cloudflare's page writes them: the account ID, the token ($ACCOUNT_ID, {ACCOUNT_ID}, "
    "$CLOUDFLARE_API_TOKEN, {API_TOKEN}) and the fine-tune's id (<FINETUNE_ID>, {FINETUNE_ID}), which the "
    "create request returns. The lab never holds your token, so it cannot put it in.",
    "The lab has not run any of these commands, and none of them has been tried against Cloudflare from this lab.",
)


def fixed_parts(template: str) -> list[str]:
    """The words of a template that are not filled in by the lab."""
    return [part for part in PART.split(template)[::2] if part]


def _fill(template: str, values: dict[str, str]) -> str:
    return PART.sub(lambda match: values[match.group(1)], template)


def commands(report: dict, rules: Rules) -> dict:
    """The commands for this export, grouped by tool, with the quotations each is made from."""
    model = report["base"]["model_id"]
    name = plan.finetune_name(report)
    values = dict(model=model, name=name, folder=".", config="adapter_config.json", weights="adapter_model.safetensors",
                  config_path="./adapter_config.json", weights_path="./adapter_model.safetensors",
                  body=json.dumps({"model": model, "name": name}))
    for fact in COST:
        rules.fact(fact)
    groups = []
    for tool, about in TOOLS.items():
        for fact in about["facts"]:
            rules.fact(fact)
        listed = []
        for owner, does, template, facts in COMMANDS:
            if owner != tool:
                continue
            for fact in facts:
                rules.fact(fact)
            listed.append(dict(does=does, text=_fill(template, values), facts=list(facts)))
        groups.append(dict(tool=tool, title=about["title"], facts=list(about["facts"]), commands=listed))
    return dict(finetune_name=name, model_id=model, facts=list(COST), groups=groups, notes=list(NOTES))
