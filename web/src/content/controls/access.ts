/**
 * Access (network mode): the sign-in page and the shared-folder picker used by the
 * dataset source forms. Each entry was written from `server/modellab/access.py`,
 * `server/modellab/config.py` and the two screen files named in `source`.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const accessControls = {
  "access.signin.token": {
    kind: "setting",
    label: "Access token",
    short: "The secret in the file access-token in the lab's data folder. The lab prints it once, on the start that creates it; later starts print the file's path. The server compares what you type with the copy it read when it started, before it lets this browser in.",
    choices: [
      ["The lab's token", "The server sets a sign-in cookie on this browser and the lab opens. The cookie holds a code derived from the token, not the token itself."],
      ["Anything else", "Refused with \"The token was not accepted.\" Each refusal counts against this computer's address (see Allowed values)."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the page never fills the token in, so it has to be copied from the computer running the lab.`,
    range: "The page trims spaces from both ends and will not send an empty token. The token the lab makes is 43 characters of letters, digits, - and _. The server reads at most 1,024 bytes of the request. After 8 refused tries from one address, every try from that address is refused, even the right token, until 30 seconds after the first refused try. Other addresses are not affected: once the lab is tracking 4,096 addresses, a further address's wrong tries are refused without being counted and its right token is still accepted. Computers that connect through loopback (the lab's own machine) are never asked for a token.",
    term: "Access token",
    notMeasured: "A secret to type, not an amount.",
    source: "web/src/features/access/AccessPage.tsx AccessPage; server/modellab/access.py sign_in, Access.allowed, load_token",
    technical: "The token is made once with secrets.token_urlsafe(32) and kept in the file access-token in the data folder, readable only by its owner (permissions 0600). The cookie is httponly, SameSite=Strict and Path=/, and is marked secure only over HTTPS. The server sets no expiry on it, so it lasts until the browser discards its session cookies. The comparison uses hmac.compare_digest, which takes the same time whichever character differs.",
  },
  "access.signin.open": {
    kind: "action",
    label: "Open lab",
    does: "Sends the token to the lab server at this page's address. If it is accepted, the server sets a sign-in cookie, the page drops everything it had read and the lab opens.",
    undo: "Sign out of this browser, on the Settings page, deletes this browser's cookie. The server sets no expiry on the cookie (a session cookie, by design), so otherwise the browser keeps it until it ends its session or you clear this site's cookies. To sign every browser out, stop the lab, delete access-token from its data folder and start the lab again: it makes a new token, and cookies made from the old one are refused. Restarting with the same file keeps every browser signed in.",
    connectsOut: "the computer running the lab, at the address in this browser's address bar",
    source: "web/src/features/access/AccessPage.tsx submit; server/modellab/access.py sign_in",
  },
  "access.folder.root": {
    kind: "setting",
    label: "Shared folder",
    short: "Chooses one of the folders the lab's operator shared at startup (MODELLAB_ROOTS). The lab reads source documents only from inside these folders.",
    choices: [
      ["Choose a shared folder", "Nothing is chosen, so the source form cannot be added."],
      ["A shared folder", "The lab lists that folder's subfolders on the lab's computer, and this folder is what the source will read unless you move into a subfolder."],
    ],
    defaultValue: "Choose a shared folder",
    defaultWhy: `${NO_REASON} Observed, not a reason: the list starts unchosen, so a folder is only read after you pick one.`,
    range: "Only the folders named in MODELLAB_ROOTS when the lab started (server/modellab/config.py). A shared folder that is disconnected is still listed; choosing it shows \"This folder is unavailable.\" The lab's own data folder is never browsable: a subfolder inside it is left out of the list, and if the operator named it (or a folder inside it) in MODELLAB_ROOTS it is listed, but choosing it shows \"The lab's own data folder is private.\"",
    term: null,
    noTermReason: "A folder an operator shares for others to read has no single wider name. The lab's glossary describes these folders under Network mode.",
    notMeasured: "A choice of folder, not an amount.",
    source: "web/src/features/access/FolderPicker.tsx FolderPicker; server/modellab/access.py roots, browse; server/modellab/config.py",
  },
  "access.folder.subfolder": {
    kind: "setting",
    label: "Subfolder",
    short: "Moves into one of the current folder's subfolders on the lab's computer. The folder you end in is the one the source form sends.",
    choices: [
      ["Stay in this folder", "Keeps the current folder."],
      ["A subfolder", "Moves into it and lists its own subfolders. Use Up one folder to go back."],
    ],
    defaultValue: "Stay in this folder",
    defaultWhy: `${NO_REASON} Observed, not a reason: the list always resets to this option after a move.`,
    range: "The real subfolders of the current folder, sorted by name. Folders that are symbolic links, and anything inside the lab's own data folder, are left out (server/modellab/access.py browse). A folder that cannot be read shows \"This folder is unavailable.\" When there are none the list is replaced by \"This folder has no subfolders.\"",
    term: null,
    noTermReason: "Moving through folders has no special name.",
    notMeasured: "A choice of folder, not an amount.",
    source: "web/src/features/access/FolderPicker.tsx move; server/modellab/access.py browse",
  },
} as const satisfies Record<string, ControlExplanation>;
