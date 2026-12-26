/**
 * Settings (`/settings`): the chat API switch, the model list and test message, the MCP
 * server switch, and deleting lab data.
 *
 * Written from `server/modellab/settings.py`, `server/modellab/openai/routes.py`,
 * `server/modellab/mcp_server/endpoint.py` and `server/modellab/reset_data.py`. Nothing here has been measured.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const settingsControls = {
  "settings.chat_api.switch": {
    kind: "setting",
    label: "Chat API",
    short: "Turns the lab's OpenAI-compatible routes under /v1 on or off. While off, the server answers every /v1 request, and this page's own model list and test message, with a 403 refusal.",
    choices: [
      ["On", "Any program on this computer can list the models that can write text and ask one for a reply, with no key, using this computer's processor. In network mode, a program on another machine that can reach the address can too, with the access token if one is required."],
      ["Off", "Every /v1 route answers 403 (\"api_switched_off\"). Nothing is deleted; the lab's own Chat is unaffected, since it uses /api/chat."],
    ],
    defaultValue: "Off",
    defaultWhy: "The code says it is off by default \"since it lets any program on this machine use the lab's models without the person opening the lab\" (server/modellab/settings.py, the module's text). It also says the switch records what the person wants and is not a security boundary: the loopback Host and Origin check is what keeps other machines and web pages out.",
    range: "On or off, saved in settings.json in the lab's data folder. The server accepts only true or false: \"yes\", \"off\" or 1 are refused (server/modellab/settings.py SettingsUpdate). A settings file that cannot be read counts as off.",
    term: "OpenAI-compatible API",
    notMeasured: "A switch, not an amount.",
    source: "server/modellab/settings.py put_settings, DEFAULTS; server/modellab/openai/routes.py OpenAIRoute (the 403 check)",
    technical: "A request from a web page still fails the lab's Host and Origin check whether the switch is on or off; a program that sends no Origin header passes it (server/modellab/openai/routes.py, the module's text).",
  },
  "settings.mcp_server.switch": {
    kind: "setting",
    label: "MCP server",
    short: "Turns the lab's MCP server at /mcp on or off. While off, /mcp is answered as an address the lab does not have (in network mode, another computer without the access token is refused first, as for /api), and no call is read or logged.",
    choices: [
      ["On", "A program on this computer, or in network mode one on another computer that sends the access token as a bearer token, can list four read-only tools and call them to read the names, settings and recorded losses of runs and the counts of datasets. Web pages and requests through a proxy are refused."],
      ["Off", "POST /mcp gets the same answer as any address the lab does not serve, once the access token is checked in network mode. Nothing is deleted; the call log in memory stays until the lab restarts."],
    ],
    defaultValue: "Off",
    defaultWhy: "The code says it is off by default, and off after an upgrade from a settings file without it, because it lets another program read the lab's records; the switch records what the person wants and is not a boundary, since anything on this computer can already read the data folder (server/modellab/settings.py, the module's text).",
    range: "On or off, saved in settings.json in the lab's data folder and read on every request to /mcp, so a change takes effect at the next request and stays across a restart. Only true or false is accepted (server/modellab/settings.py SettingsUpdate). A settings file that cannot be read counts as off, and the data reset deletes the file, which turns it off.",
    term: "MCP server",
    notMeasured: "A switch, not an amount.",
    source: "server/modellab/settings.py put_settings, DEFAULTS; server/modellab/mcp_server/endpoint.py McpRoute, switched_on",
    technical: "Switched on, a request is still refused when it carries an Origin, a Sec-Fetch-Site other than none or a forwarding header, comes from another computer without the token, is not JSON, is over 16 KiB, or is over the allowance of 20 a burst then 60 a minute (server/modellab/mcp_server/endpoint.py, the module's text).",
  },
  "settings.models.model": {
    kind: "setting",
    label: "Model",
    short: "Chooses which model name the test message below is sent to. It changes nothing on the server; another program sends its own name.",
    choices: [
      ["lab-<run id>", "The run's latest saved checkpoint or snapshot when the request starts. After the run saves again, the same name opens the newer weights."],
    ],
    defaultValue: "The first name in the list, which is the newest run",
    defaultWhy: `${NO_REASON} Observed, not a reason: the server lists runs newest first (server/modellab/training/runs.py RunStore.list), and the screen takes the first name.`,
    range: "Only the names the server lists: runs with at least one saved step whose model can write text. A name the server no longer lists drops back to the first one. With none, the screen says \"No models yet\".",
    term: null,
    noTermReason: "The lab's model names for the compatible API; the API's field is simply model.",
    notMeasured: "A choice of model, not an amount.",
    source: "web/src/features/settings/SettingsScreen.tsx AvailableModels; server/modellab/openai/routes.py list_models, find_model",
  },
  "settings.models.refresh": {
    kind: "action",
    label: "Refresh model names",
    does: "Asks the server again for the model names it lists, so a run that has saved since the page opened appears. It changes nothing; while a request is under way, pressing again does nothing.",
    undo: "Nothing changes, so there is nothing to undo.",
    connectsOut: false,
    source: "web/src/features/settings/SettingsScreen.tsx AvailableModels; server/modellab/openai/routes.py list_models",
  },
  "settings.test.message": {
    kind: "setting",
    label: "Message",
    short: "The text sent as one user message in the test request. The lab writes it into the chat script as a \"You\" line, and the model continues the script.",
    up: "A longer message gives the model more to continue from. A script longer than the model's context length is not refused: the model reads only its last context-length tokens.",
    down: "A shorter message gives less to continue from. A blank message cannot be sent: the button stays unavailable.",
    defaultValue: "The rain fell on",
    defaultWhy: NO_REASON,
    range: "Any text that is not blank; the whole request may be at most 1 MiB, or the server refuses it. A line break inside the message becomes a space. The reply is at most 32 new tokens and ends at the first line break the model writes.",
    term: "Chat completion",
    notMeasured: "Free text, not an amount.",
    source: "web/src/features/settings/SettingsScreen.tsx TryMessage; server/modellab/openai/routes.py lab_conversation, _prepare_completion, MAX_COMPLETION_BYTES; server/modellab/chat/routes.py _one_line",
  },
  "settings.test.send": {
    kind: "action",
    label: "Send test message",
    does: "Sends the message to the chosen model through the chat API and shows its reply. It asks for up to 32 new tokens, sets no temperature (so 1), no top-k (every token kept) and no seed (so a random one), and changes no weights.",
    undo: "Nothing is saved, so there is nothing to undo. Sending again draws a new random seed, so the reply can differ.",
    connectsOut: false,
    source: "web/src/features/settings/SettingsScreen.tsx TryMessage; server/modellab/openai/routes.py chat_completions, _options",
  },
  "settings.access.sign_out": {
    kind: "action",
    label: "Sign out of this browser",
    does: "Asks the lab to delete this browser's sign-in cookie, then shows the sign-in page. Only browsers that opened the lab with the access token see it. Other browsers stay signed in.",
    undo: "Enter the access token again to sign back in. Signing out does not change the token: the cookie holds a code made from the token, so a copy of the cookie taken earlier still works until the token file is replaced (stop the lab, delete access-token from its data folder, start it again).",
    connectsOut: false,
    source: "web/src/features/settings/SettingsScreen.tsx SignOut; server/modellab/access.py sign_out",
  },
  "settings.reset.preview": {
    kind: "action",
    label: "Preview deletion",
    does: "Asks the server to list which recognised folders and files in the data folder a reset would delete. It deletes nothing, and gives a confirmation token that lasts five minutes.",
    undo: "Nothing changes, so there is nothing to undo. Keep my data closes the list; the token simply expires.",
    connectsOut: false,
    source: "server/modellab/reset_data.py preview (the token expires 300 seconds after it is issued)",
  },
  "settings.reset.confirmation": {
    kind: "setting",
    label: "Type DELETE MODEL LAB DATA to confirm",
    short: "A typed safety check: the delete button stays unavailable until this field holds the server's phrase exactly, and the server refuses any other phrase.",
    choices: [
      ["The exact phrase", "Permanently delete lab data becomes available, if the preview listed something to delete."],
      ["Anything else", "The delete button stays unavailable. Case, spaces and spelling must all match."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the field is emptied each time a preview arrives (web/src/features/settings/ResetData.tsx).`,
    range: "Only \"DELETE MODEL LAB DATA\". The server checks the phrase again and refuses anything else (server/modellab/reset_data.py ResetRequest).",
    term: null,
    noTermReason: "A typed confirmation like this has no standard name.",
    notMeasured: "A safety check, not an amount.",
    source: "web/src/features/settings/ResetData.tsx; server/modellab/reset_data.py ResetRequest",
  },
  "settings.reset.delete": {
    kind: "action",
    label: "Permanently delete lab data",
    does: "Deletes the entries the preview listed (datasets, tokenisers, runs, uploads, downloads, recorder evidence, settings and the rest), then reloads the page. The server refuses if the preview is over five minutes old, if anything in the list changed since, or if any work is running.",
    undo: "It cannot be undone. Files on named storage locations, archives and original source files are not deleted, but the lab forgets its connections to them.",
    connectsOut: false,
    source: "server/modellab/reset_data.py reset, COLLECTIONS, _assert_idle",
  },
} as const satisfies Record<string, ControlExplanation>;
