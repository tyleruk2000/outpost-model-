/**
 * Shared components (`web/src/components`): the sampling fields used by Chat and by
 * Explore's Step through, the private-model consent, the copy buttons and Try again.
 *
 * The sampling fields are one component on two screens that use them differently;
 * each entry says where they differ. Written from `server/modellab/model/sampling.py`,
 * `server/modellab/generation_limits.py` (the limits, which the page reads from
 * `GET /api/limits`) and the two screens. `server/tests/test_controls_registry.py`
 * checks every range below against those limits.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";
const SAMPLING = "server/modellab/model/sampling.py";
const LIMITS = "server/modellab/generation_limits.py GPT_LIMITS";

export const componentsControls = {
  "components.generation.temperature": {
    kind: "setting",
    label: "Temperature",
    short: "Divides every next-token score before softmax turns the scores into probabilities. Below 1 the likeliest tokens get more of the probability, above 1 it spreads out, and 0 always takes the highest score.",
    up: "Flatter probabilities: more varied, more surprising text, with unlikely tokens picked more often, and more mistakes. The code notes that far above 1 every token is about equally likely.",
    down: "Sharper probabilities: the favourite wins more often, so text is more predictable and repetitive. Below 0.0001 it is treated as 0, greedy decoding: the single highest score every time, and the seed then changes nothing.",
    defaultValue: "1",
    defaultWhy: `${NO_REASON} Observed, not a reason: at 1 the scores are not changed, so the picks follow the model's own probabilities (${SAMPLING} adjust).`,
    range: "0 to 100, the server's limit (MAX_TEMPERATURE, whose comment says higher \"would show nothing new\"). A number outside, or an empty field, stays in the field with a message saying what the server takes, and the screen sends nothing until it is corrected.",
    term: "Temperature",
    notMeasured: "No recorded experiment in docs/experiments.md changes the temperature. Chat's temperature experiment measures two temperatures on this computer when you run it.",
    source: `${SAMPLING} adjust, MAX_TEMPERATURE; ${LIMITS}; web/src/components/GenerationSettings.tsx`,
  },
  "components.generation.top_k": {
    kind: "setting",
    label: "Top-k",
    short: "Keeps only the k highest-scoring tokens before the random pick; every other token's probability becomes exactly 0. 0 keeps every token.",
    up: "More candidates stay possible. At the vocabulary size or above, nothing is cut.",
    down: "Fewer candidates: the long tail of unlikely tokens, which can derail the text, is cut off. 1 always takes the highest score, like greedy decoding.",
    defaultValue: "0: keep every token",
    defaultWhy: `${NO_REASON} Observed, not a reason: with 0 the picks follow the full distribution after temperature (${SAMPLING} adjust).`,
    range: "Whole numbers from 0, with no upper limit: the server keeps every token when k is at least the vocabulary size, and Explore's Step through, which knows the vocabulary, says so beside the field. An empty field means 0. A fraction or a negative number stays in the field with a message saying what the server takes, and the screen sends nothing until it is corrected.",
    term: "Top-k",
    notMeasured: "No recorded experiment changes top-k.",
    source: `${SAMPLING} adjust; ${LIMITS}; web/src/components/GenerationSettings.tsx; server/modellab/chat/routes.py GenerateOptions`,
  },
  "components.generation.max_new_tokens": {
    kind: "setting",
    label: "Maximum new tokens",
    short: "The most tokens one Chat reply may write. A reply can end sooner: at the first line break the model writes, or when you press Stop.",
    up: "Longer replies become possible. Each token is one more pass through the model: with the key-value cache it runs only the new token, but once the text is longer than the context length every pass reruns the whole window, so later tokens can cost more. Chat keeps to no limit on estimated multiply-adds, unlike generation in Explore and the lessons, which refuses a request on the lab's own GPT that would need more than 1.2 trillion (sized so the lab's own presets fit with a vocabulary of up to 8,192 tokens): a Chat reply's maximum is only a ceiling, since the reply ends at its first line break, and a long conversation would otherwise stop working on larger models. A long reply is slower instead. Time per token is not recorded in docs/experiments.md; Chat's Measure native inference option times your own replies.",
    down: "Replies are cut off sooner, even in the middle of a word or sentence.",
    defaultValue: "100 in Chat",
    defaultWhy: `${NO_REASON} Observed, not a reason: Chat starts from the server's own default for a request that names none, read from GET /api/limits (${LIMITS}).`,
    range: "Whole numbers from 1 to 500, the server's limit for one request. A number outside, or an empty field, stays in the field with a message saying what the server takes, and the screen sends nothing until it is corrected. Only Chat shows this field; Step through writes one token or 20 at a time.",
    term: "Reply budget",
    notMeasured: "No recorded experiment changes the reply length.",
    source: `${LIMITS}; server/modellab/chat/routes.py GenerateOptions, chat (no multiply-add limit), generate, work; server/modellab/generation_limits.py GENERATION_MAX_MACS; ${SAMPLING} generate (the loop runs at most this many times), _next_logits`,
  },
  "components.generation.seed": {
    kind: "setting",
    label: "Seed",
    short: "The starting number of the random generator that makes each pick. With the same model, text, settings and seed, the same tokens are written every time.",
    choices: [
      ["The same seed", "Repeats the same picks, so a reply or a step can be reproduced exactly."],
      ["Another seed", "Another sequence of random draws, which can give different text; when one token holds nearly all the probability the picks may be the same. No seed is better than another."],
    ],
    defaultValue: "0",
    defaultWhy: NO_REASON,
    range: "Whole numbers from 0. The server takes up to 9,223,372,036,854,775,807 (2^63 − 1). Chat takes up to 2^53 − 1 − 1,000,000 and Step through up to 2^53 − 1 − 500, so each can still count up from it exactly; a larger seed, a fraction or an empty field stays in the field with a message saying why, and the screen sends nothing until it is corrected. Chat draws reply n with seed + n − 1; Step through draws step i with seed + i, and Run 20 from step n uses one generator seeded seed + n. With temperature 0 or top-k 1 the seed changes nothing.",
    term: "Seed",
    notMeasured: "Not an amount: a seed chooses which random draws are made, not how good they are.",
    source: `${SAMPLING} generate (torch.Generator().manual_seed); ${LIMITS}; web/src/features/chat/useConversation.ts; web/src/features/explore/branching.ts stepSeed`,
  },
  "components.private_model.consent": {
    kind: "setting",
    label: "Use this private model",
    short: "Confirms that you want to use a model trained on a dataset marked private, which may repeat parts of that writing word for word. Until it is ticked, the screen sends no request to that model.",
    choices: [
      ["Ticked", "Requests to this model carry confirm_private, and the server lets them through."],
      ["Clear", "The screen's actions for this model stay unavailable; the server refuses an unconfirmed request with a 403."],
    ],
    defaultValue: "Clear",
    defaultWhy: `${NO_REASON} Observed, not a reason: it is never saved, and is cleared again whenever the page shows a different run or training dataset (web/src/components/PrivateModelConsent.tsx usePrivateModelConsent).`,
    range: "On or off, for the model and dataset shown, on this page only.",
    term: "Private dataset",
    notMeasured: "A confirmation, not an amount.",
    source: "web/src/components/PrivateModelConsent.tsx; server/modellab/datasets/provenance.py require_private_training_confirmation",
  },
  "components.reproduce.copy": {
    kind: "action",
    label: "Copy Python",
    does: "Copies the whole Python program shown below to your clipboard, to paste into a file and run yourself. Nothing is sent or run.",
    undo: "Nothing in the lab changes. The clipboard keeps the program until you copy something else.",
    connectsOut: false,
    source: "web/src/components/ReproduceBody.tsx Program",
  },
  "components.run_by_hand.copy": {
    kind: "action",
    label: "Copy",
    does: "Copies the shell commands shown beside it to your clipboard, to paste into a terminal yourself. Nothing is sent or run from here.",
    undo: "Nothing in the lab changes. The clipboard keeps the commands until you copy something else.",
    connectsOut: false,
    source: "web/src/components/RunTrainingByHand.tsx CommandBlock",
  },
  "components.deletion.preview": {
    kind: "action",
    label: "Delete",
    does: "Asks the lab to list exactly what this deletion would remove: each file or folder inside the lab's data folder, its size measured now, and any saved record that still uses it. Nothing is deleted or changed by asking.",
    technical: "The list comes back with a token, an HMAC-SHA256 of the list keyed with a secret the lab chose when it started. The token lasts ten minutes and ends when the lab restarts.",
    undo: "Nothing to undo: listing changes nothing.",
    connectsOut: false,
    source: "web/src/components/ConfirmDeletion.tsx serverDeletion; server/modellab/deletion.py preview",
  },
  "components.deletion.confirm": {
    kind: "action",
    label: "Delete what is listed",
    does: "Deletes exactly the items the list above shows, and nothing else. The lab lists them again first and refuses if anything changed since the list was made, if it is more than ten minutes old, if work is running on them, or if a saved record still uses one of them. Links are never followed and nothing outside the lab's data folder is touched.",
    undo: "Cannot be undone: the files are removed from the disk, not moved to a bin.",
    connectsOut: false,
    source: "web/src/components/ConfirmDeletion.tsx; server/modellab/deletion.py confirm, remove",
  },
  "components.error.retry": {
    kind: "action",
    label: "Try again",
    does: "Repeats what just failed. On most screens that reads the data again; on some it repeats the request that failed, such as a submission, a calculation or an export.",
    undo: "As for the request it repeats; a repeated read changes nothing.",
    connectsOut: "Only if the request it repeats does; that request's own explanation says where.",
    source: "web/src/components/StateViews.tsx ErrorState (the retry each screen passes)",
  },
} as const satisfies Record<string, ControlExplanation>;
