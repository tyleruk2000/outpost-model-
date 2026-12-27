/**
 * Train → Run elsewhere (`/train/run-elsewhere`, lab-4gh.10): Export for Workers AI, which
 * sends nothing, and part 4's deploy plan, deploy, comparison and deletion. Only three
 * presses connect out: Send to Cloudflare, Run on Workers AI and Delete it on Cloudflare,
 * each with the account ID and token typed on the page.
 *
 * Written from `server/modellab/remote_run/export.py`, `plan.py`, `cloudflare.py`,
 * `deploys.py`, `run_here.py`, `routes.py` and `web/src/features/remoteRun/`.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const TOKEN_HELD = "The page reads the token from its field when you press, and empties the field at once; the server holds it for that one action and lets go of it when the action ends. It is never written to disk, logged or returned.";

export const remoteRunControls = {
  "remoteRun.export.start": {
    kind: "action",
    label: "Export for Workers AI",
    does: "Writes this adapter as the two files Workers AI asks for, in float16, into the lab's data folder, after checking every recorded rule; then reads them back and checks them again. Sends nothing.",
    technical: "If any check fails, nothing is kept: the files are written into a hidden folder that is renamed into place only when every check has passed, and never over another export. The tensor names and the number type follow PEFT's own adapter files; Cloudflare's pages do not state them.",
    undo: "Delete the export in Storage, under Other saved records. Nothing was sent, so there is nothing to undo elsewhere.",
    connectsOut: false,
    source: "server/modellab/remote_run/routes.py make_export; server/modellab/remote_run/export.py export, plan_files, _after; server/modellab/remote_run/peft_format.py write_safetensors",
  },
  "remoteRun.deploy.export": {
    kind: "setting",
    label: "Export to deploy",
    short: "Chooses which saved export the plan, the deploy and the comparison use. Changing it clears a plan already shown.",
    choices: [
      ["A saved export", "Its two files, as they are now, are what Show what will be sent lists and Deploy would send."],
    ],
    defaultValue: "The newest export",
    defaultWhy: `${NO_REASON} Observed, not a reason: the list is newest first and the first is chosen.`,
    range: "Only the exports saved in this lab, at most 20. An export whose files no longer have their recorded SHA-256 is refused when the plan is made.",
    term: null,
    noTermReason: "A choice among the lab's own saved exports has no wider name.",
    notMeasured: "A choice of export, not an amount.",
    source: "web/src/features/remoteRun/DeploySection.tsx Deploy; server/modellab/remote_run/export.py read_files",
  },
  "remoteRun.deploy.account": {
    kind: "setting",
    label: "Account ID",
    short: "Your Cloudflare account's ID, which goes into the address of every request. Typed for each action; the lab keeps it only as a SHA-256 in a deploy record.",
    choices: [
      ["Your account ID", "Show what will be sent makes the plan with it in every address. Delete on Workers AI and Run on Workers AI check it against the deploy's record before sending anything."],
      ["Another account's ID", "Refused before anything is sent when it does not match the deploy's record."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the page never fills it in, so nothing about an account is remembered between visits.`,
    range: "Letters and digits only, 1 to 64 of them, so nothing typed can change the address. Cloudflare's example IDs are 32 hexadecimal characters; that is not checked.",
    term: "Account ID",
    notMeasured: "An identifier to type, not an amount.",
    source: "web/src/features/remoteRun/DeploySection.tsx Deploy; server/modellab/remote_run/plan.py ACCOUNT_ID; server/modellab/remote_run/deploys.py sha",
  },
  "remoteRun.deploy.token": {
    kind: "setting",
    label: "API token",
    short: "A Cloudflare API token with Workers AI edit permission, from your own account, for the one action you press next.",
    choices: [
      ["A token", "Sent only in the Authorization header of that action's requests to api.cloudflare.com."],
      ["Empty", "Deploy, Run on Workers AI and Delete on Workers AI stay disabled."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the token is never stored, so there is nothing to fill in.`,
    range: "Printable characters with no spaces, 1 to 400 of them; anything else is refused without being repeated. " + TOKEN_HELD,
    term: "Cloudflare API token",
    notMeasured: "A secret to type, not an amount.",
    source: "web/src/features/remoteRun/DeploySection.tsx useSecrets; server/modellab/remote_run/cloudflare.py Action, TOKEN; server/modellab/remote_run/routes.py DeployRequest",
    technical: "Cloudflare's getting-started page says a custom token needs Workers AI - Read and Workers AI - Edit. Delete the token in Cloudflare's dashboard when you no longer need it. Python cannot wipe a string from memory: letting go of it means nothing in the lab refers to it any more.",
  },
  "remoteRun.plan.show": {
    kind: "action",
    label: "Show what will be sent",
    does: "Makes the deploy plan from the chosen export's files and your account ID: each request's method, address, headers and body, and their sizes. Sends nothing.",
    technical: "The plan is held in the lab server's memory for ten minutes, with the account ID, so Deploy can send exactly it; it is not written. Every part names the quotation from Cloudflare's pages it rests on, or says it is not verified.",
    undo: "Nothing to undo: it only reads the export.",
    connectsOut: false,
    linkTerms: ["deploy plan"],
    source: "server/modellab/remote_run/routes.py make_plan; server/modellab/remote_run/plan.py deploy; server/modellab/remote_run/deploys.py hold_plan",
  },
  "remoteRun.deploy.start": {
    kind: "action",
    label: "Deploy",
    does: "Asks once more before anything is sent, naming the host and the bytes. Offered only while the plan on screen is the plan the lab holds.",
    undo: "Not now closes the question; nothing was sent.",
    connectsOut: false,
    source: "web/src/features/remoteRun/DeploySection.tsx Deploy",
  },
  "remoteRun.deploy.confirm": {
    kind: "action",
    label: "Send to Cloudflare",
    does: "Sends the plan's three requests to api.cloudflare.com with your token: create the fine-tune, then upload each of the two files to it. Each request's status and time are shown as it goes.",
    technical: "Refused before anything is sent unless the plan is current (and it is sent once), the export's files still have the plan's SHA-256 and nothing else is sending. No redirect is followed. Limits: connect 10 s, each wait 30 s, each request 120 s from send to the end of its reply, the whole deploy 300 s, each reply 1 MiB. Nothing retries. " + TOKEN_HELD,
    undo: "Delete on Workers AI removes the fine-tune from your account. A request already sent cannot be taken back.",
    connectsOut: "api.cloudflare.com, your Cloudflare account",
    source: "server/modellab/remote_run/routes.py deploy; server/modellab/remote_run/deploys.py start_deploy, _send_deploy; server/modellab/remote_run/cloudflare.py Action.send",
  },
  "remoteRun.deploy.stop": {
    kind: "action",
    label: "Stop",
    does: "Stops the deploy before the next part it would send. A request already sent stays sent, and the record says what may be on your account.",
    undo: "Show the plan again and deploy again; a fine-tune already made stays until you delete it.",
    connectsOut: false,
    source: "server/modellab/remote_run/routes.py stop_deploy; server/modellab/remote_run/deploys.py stop; server/modellab/remote_run/cloudflare.py Action._check",
  },
  "remoteRun.deploy.delete": {
    kind: "action",
    label: "Delete on Workers AI",
    does: "Asks once more before deleting this fine-tune from your account. Needs the account ID this deploy used and a token.",
    undo: "Keep it closes the question; nothing was sent.",
    connectsOut: false,
    source: "web/src/features/remoteRun/DeploySection.tsx RecordCard",
  },
  "remoteRun.deploy.delete_confirm": {
    kind: "action",
    label: "Delete it on Cloudflare",
    does: "Lists your fine-tunes, finds the one with this deploy's recorded name, checks its id against the recorded one, then deletes it. Works after a restart: the lab keeps the name, not the token.",
    technical: "Refused before any request when the account ID does not hash to the recorded one. If the name is not listed, the record says it was not found. The same limits as a deploy apply. " + TOKEN_HELD,
    undo: "Cannot be undone: deploy the export again to make a new fine-tune.",
    connectsOut: "api.cloudflare.com, your Cloudflare account",
    source: "server/modellab/remote_run/routes.py delete_deploy; server/modellab/remote_run/deploys.py delete",
  },
  "remoteRun.deploy.forget": {
    kind: "action",
    label: "Forget this record",
    does: "Asks once more before the lab forgets this deploy record.",
    undo: "Keep it closes the question.",
    connectsOut: false,
    source: "web/src/features/remoteRun/DeploySection.tsx RecordCard",
  },
  "remoteRun.deploy.forget_confirm": {
    kind: "action",
    label: "Forget it",
    does: "Removes the lab's record of this deploy. It deletes nothing on Cloudflare: a fine-tune still there stays, and the lab can no longer find it for you.",
    undo: "Cannot be undone.",
    connectsOut: false,
    source: "server/modellab/remote_run/routes.py forget_deploy; server/modellab/remote_run/deploys.py forget",
  },
  "remoteRun.compare.prompt": {
    kind: "setting",
    label: "Prompt",
    short: "The text both sides are given, exactly as written: the lab applies no template, and asks Cloudflare to apply none (raw: true).",
    choices: [
      ["The example", "A support-desk question in Mistral's [INST] form."],
      ["Your own text", "Given to both sides as it is."],
    ],
    defaultValue: "[INST] My order arrived damaged. What do I do? [/INST]",
    defaultWhy: "The design's worked example (docs/superpowers/specs/2026-12-26-train-here-run-there-design.md, One worked example, step 6); the lab's test adapter has no held-back examples to take one from. Set in web/src/features/remoteRun/DeploySection.tsx EXAMPLE_PROMPT.",
    range: "1 to 2,000 bytes of text.",
    term: null,
    noTermReason: "The text given to a model has no single wider name here than prompt, which the glossary does not define as a setting.",
    notMeasured: "Text to type, not an amount.",
    source: "web/src/features/remoteRun/DeploySection.tsx Compare; server/modellab/remote_run/plan.py run, MAX_PROMPT_BYTES",
  },
  "remoteRun.compare.here": {
    kind: "action",
    label: "Run here",
    does: "Runs the prompt three times on a tiny model on this computer with the export's own files applied, and measures each run. Sends nothing.",
    technical: "Mistral 7B's weights are not on this machine, so the tiny model has Mistral's layout and random weights, sized from the adapter, with the prompt's bytes as its tokens: its reply means nothing. Greedy: the likeliest next byte each time.",
    undo: "Nothing to undo: nothing is saved.",
    connectsOut: false,
    source: "server/modellab/remote_run/routes.py compare; server/modellab/remote_run/run_here.py run_here",
  },
  "remoteRun.compare.there": {
    kind: "action",
    label: "Run on Workers AI",
    does: "Sends the prompt three times to Workers AI with this export's fine-tune applied, and measures each reply by the lab's clock, network included.",
    technical: "Each request is the one shown under What Run on Workers AI sends. Refused before anything is sent when the account ID does not match the deploy's record. " + TOKEN_HELD,
    undo: "Nothing to undo: the requests were answered. Nothing is saved.",
    connectsOut: "api.cloudflare.com, your Cloudflare account",
    source: "server/modellab/remote_run/routes.py compare; server/modellab/remote_run/deploys.py run_there",
  },
} as const satisfies Record<string, ControlExplanation>;
