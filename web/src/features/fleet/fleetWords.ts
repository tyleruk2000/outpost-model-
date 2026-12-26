/**
 * The words for every state an add or a check can end in, built from the error's code
 * and its checked fields only (server: `fleet/errors.py`, `client.py`, `addresses.py`,
 * `schemas.py`, `machines.py`, `controller_routes.py`). A machine's own text is never
 * part of them: a machine's refusal is shown beside them as a quoted, labelled line
 * (`quote`), as text. Where the answer that led to a state was not signed, the words say
 * what the address answered, not that it is so.
 *
 * Each field is read with its type checked, since what a check returns was read from a
 * machine and stored as it was.
 */

/** The lab's own numbers these words name (server constants). */
const TIME_WINDOW_S = 300; // fleet/protocol.py TIME_WINDOW_S
const FLEET_PROTOCOL = 2; // fleet/protocol.py FLEET_PROTOCOL
const MAX_EXCHANGES = 8; // fleet/client.py MAX_CONCURRENT
const MAX_MACHINES = 16; // fleet/machines.py MAX_MACHINES
const MAX_ADDRESS_LENGTH = 300; // fleet/addresses.py MAX_ADDRESS_LENGTH

/** Which field of the add form a refusal is about, so focus can go there. */
export type FieldName = "name" | "address" | "key";

export type Tone = "ok" | "warn" | "danger";

export interface StateWords {
  /** One or two words for the state, shown with its mark ("Not answering"). */
  title: string;
  tone: Tone;
  /** What happened. */
  what: string;
  /** What to do next. */
  next: string;
  /** A machine's own words, to show quoted and labelled; never part of `what` or `next`. */
  quote?: { code: string; message: string; hint: string };
  /** The add form's field to fix, if the refusal is about one. */
  field?: FieldName;
  /** A command to show in code, after `next` (the chmod for an unsafe store). */
  command?: string;
}

type Fields = Readonly<Record<string, unknown>>;

const text = (value: unknown, pattern: RegExp): string | null =>
  typeof value === "string" && pattern.test(value) ? value : null;
const whole = (value: unknown): number | null =>
  typeof value === "number" && Number.isSafeInteger(value) ? value : null;
const counted = new Intl.NumberFormat("en-GB");

const UNSIGNED = "The answer was not signed, so this is what it said, not something checked.";
const IDENTITY = /^[0-9a-f]{32}$/;
const CODE = /^[a-z0-9_]{1,64}$/;
const HOST = /^[\x21-\x7e]{1,300}$/;

const FORM = "Write the address as http://name:port, for example http://192.168.1.20:8321.";

const UNREACHABLE: Record<string, [string, string]> = {
  refused: ["Nothing at that address accepted the connection.", "Check the address and port, and that the other lab is running with fleet access on."],
  timeout: ["No answer came in time.", "Check that the machine is on and on the same network, then try again."],
  no_route: ["This computer has no route to that address.", "Check that both computers are on the same network, and any firewall between them."],
  name_not_found: ["The name was not found.", "Check the name, or use the machine's IP address instead."],
  dropped: ["The connection closed before the answer was complete.", "Check again. If it keeps happening, check the network between the two computers."],
};

const ADDRESS: Record<string, [string, string]> = {
  empty: ["No address was given.", FORM],
  too_long: [`The address is longer than ${MAX_ADDRESS_LENGTH} characters.`, FORM],
  characters: ["The address holds spaces or control characters.", FORM],
  https: ["Addresses starting with https:// are not in this version: machines are reached over plain HTTP.",
    "Use http://. To keep the traffic private, reach the machine through an SSH tunnel or a private network."],
  scheme: ["The address must start with http://.", FORM],
  fragment: ["The address has a fragment (a part after #).", FORM],
  query: ["The address has a query (a part after ?).", FORM],
  path: ["The address has a path after the port.", FORM],
  user: ["The address has a user name or password in it.", "Leave them out: the fleet key is typed in its own field."],
  port: ["The address has no port, or not a whole number from 1 to 65535 without leading zeros.", FORM],
  name: ["The part before the port is not a host name or an IP address. An IPv6 address goes in brackets.",
    "For example http://192.168.1.20:8321, http://desk.local:8321 or http://[fd00::1]:8321."],
  trailing_dot: ["The host name ends with a dot.", "Leave out the dot at the end."],
  ipv4_spelling: ["That is not an IPv4 address written as four numbers from 0 to 255.",
    "Write it as four numbers separated by dots, without leading zeros, for example 192.168.1.20."],
};

const RULES: Record<string, string> = {
  unspecified: "an unspecified address (0.0.0.0 or ::), which means this computer",
  link_local: "a link-local address (169.254.0.0/16 or fe80::/10), where cloud metadata services live",
  cloud_metadata: "a cloud provider's metadata address",
  multicast: "a multicast address",
  broadcast: "a broadcast address",
  own_port: "this lab itself (its own port on this computer)",
};

/** Lab words for codes a machine may refuse a check with (`peer_auth.py`, the lab's own errors). */
const MACHINE_CODES: Record<string, string> = {
  fleet_busy: "The machine is busy with other requests. Try again in a moment.",
  internal_error: "Something went wrong on the machine. The terminal where its lab runs has the details.",
  not_found: "The machine does not offer that request; it may run an older lab. Compare the two labs' versions.",
  fleet_run_too_large: "Send a smaller run, within the limits the machine named, or train this one on the machine itself.",
  fleet_sent_runs_full: "The person at that machine can delete runs sent to it, on its Runs screen or in Storage; stopping a run does not free its place.",
  fleet_tokenisers_full: "The person at that machine can delete received tokenisers, on its Tokenisers screen or in Storage, then you can send again.",
  fleet_datasets_full: "The person at that machine can delete received datasets, on its Datasets screen or in Storage, then you can send again.",
  fleet_wrong_machine: "The machine says the request was signed for another machine. Check again; if it keeps happening, remove this machine and add it again.",
};

/** What an address kind (`addresses.py`: judged on what the name resolved to) means for
 * who can read the traffic, which is signed but not encrypted. */
export function addressKindWords(kind: unknown): { title: string; short: string; who: string } {
  switch (kind) {
    case "loopback":
      return { title: "This computer (loopback)", short: "this computer",
        who: "The traffic does not leave this computer. If the address is an SSH tunnel's, the tunnel carries it on to the other computer encrypted." };
    case "private":
      return { title: "A private network", short: "a private network",
        who: "The traffic crosses your home or office network (or a private network tool such as Tailscale): anyone who can see that network's traffic, such as another device on the same network, can read it, unless the network tool encrypts it." };
    case "other":
      return { title: "Neither this computer nor a private network", short: "an address that may cross the internet",
        who: "The traffic may cross the internet, where anyone on its path can read it. Use an SSH tunnel for this machine." };
    default:
      return { title: "Not known", short: "an address of a kind not known", who: "Treat the traffic as readable by anyone on its path." };
  }
}

/** A command a person can paste: the path in single quotes. */
function quoted(path: string): string {
  return `'${path.replaceAll("'", "'\\''")}'`;
}

/**
 * The words for `code` with its `fields`. `machineName` labels a machine's own words;
 * `dataDir` (this lab's data folder, from `/api/system`) completes the chmod command.
 * `serverWords` is used only for a code this screen does not know (the lab's own words).
 * `afterConfirming` marks the end of a send already under way: something (at least the
 * dataset's announcement) may have left, so its words say nothing more was sent.
 */
export function stateWords(code: string, fields: Fields = {}, options: {
  machineName?: string; dataDir?: string | null; adding?: boolean; serverWords?: { message: string; hint: string | null };
  afterConfirming?: boolean;
} = {}): StateWords {
  const { machineName = "The machine", dataDir, adding = false, afterConfirming = false } = options;
  const nothing = afterConfirming ? "Nothing more was sent" : "Nothing was sent";
  switch (code) {
    case "reachable":
      return { title: "Reachable", tone: "ok", what: "The machine answered, signed with its key.", next: "" };
    case "fleet_unreachable": {
      const reason = text(fields.reason, CODE);
      const [what, next] = (reason && UNREACHABLE[reason]) || ["The machine could not be reached.", "Check the address, and that the machine is on, then try again."];
      return { title: "Not answering", tone: "warn", what, next };
    }
    case "fleet_not_a_lab": {
      const status = whole(fields.status);
      return { title: "Not a Model lab", tone: "warn",
        what: `Something answered at that address${status === null ? "" : ` (HTTP status ${status})`}, but not as a Model lab does.`,
        next: "Check the address and port of the other machine's lab." };
    }
    case "fleet_access_off":
      return { title: "Fleet access off", tone: "warn",
        what: `The address answered as a Model lab with fleet access off. ${UNSIGNED}`,
        next: "On that computer, restart its lab with MODELLAB_FLEET_PEER=1 (see Turn on fleet access on the other computer), then try again." };
    case "fleet_host_refused": {
      const host = text(fields.host, HOST);
      return { title: "Name not accepted", tone: "warn",
        what: `The address answered that it does not accept the name it was asked by${host ? ` (${host})` : ""}. ${UNSIGNED}`,
        next: "If a Model lab runs there, start it in network mode with that name or address in MODELLAB_HOSTS. A lab not in network mode (or in the container) answers only to 127.0.0.1 and localhost: reach it through an SSH tunnel and add the tunnel's 127.0.0.1 address instead.",
        field: "address" };
    }
    case "fleet_key_rejected":
      return { title: "Key refused", tone: "danger",
        what: `The address answered that it refused the key. ${UNSIGNED}`,
        next: adding
          ? "Check that you copied the whole key from that machine's fleet-key file, and that the address is that machine's."
          : "If its key was replaced, remove this machine and add it again with the new key.",
        field: "key" };
    case "fleet_answer_unsigned":
      return { title: "Answer not signed", tone: "danger",
        what: "An answer came back that did not verify with this machine's key, so the lab did not use it.",
        next: "Check again. If it keeps happening, another program may be answering at this address, or something between the two computers may be changing the traffic." };
    case "fleet_identity_changed": {
      const pinned = text(fields.pinned, IDENTITY);
      const answered = text(fields.answered, IDENTITY);
      const ids = pinned && answered ? `: its identity is ${answered}, not ${pinned}, the one added` : "";
      return { title: "Identity changed", tone: "danger",
        what: `A different machine now answers at this address${ids}. Nothing will be sent to it.`,
        next: "If that is intended (its data folder was replaced, or another lab now runs there), remove this machine and add it again with that machine's key. The lab never changes the identity it pinned, so removing and adding it again is the only way to use this machine." };
    }
    case "fleet_clock": {
      const difference = whole(fields.difference_s);
      const words = difference === null ? "That machine's clock differs from this one's"
        : `That machine's clock is ${counted.format(Math.abs(difference))} seconds ${difference > 0 ? "ahead of" : "behind"} this one`;
      return { title: "Clocks differ", tone: "warn",
        what: `${words}; the labs accept at most ${TIME_WINDOW_S} seconds.`,
        next: "Set the machine's clock (a Raspberry Pi without a clock battery sets it once it is on the network), then try again." };
    }
    case "fleet_protocol_mismatch": {
      const there = whole(fields.machine_protocol);
      const here = whole(fields.lab_protocol) ?? FLEET_PROTOCOL;
      const spoken = there === null ? "an unknown fleet protocol" : `fleet protocol ${there}`;
      const what = fields.verified === true
        ? `That machine speaks ${spoken}; this lab speaks ${here}.`
        : `The address answered that it speaks ${spoken}; this lab speaks ${here}. The answer was not signed, so this is the machine's own claim.`;
      // The two labs cannot work together until both speak the same protocol; the
      // numbers say which one is older.
      const older = there === null || there === here ? "the older lab" : there < here ? "the lab on that machine" : "this lab";
      return { title: "Protocol differs", tone: "warn", what,
        next: `Update ${older} (git pull, then restart it), then check again. Until then, that machine refuses every request from this lab.` };
    }
    case "fleet_answer_too_large": {
      const limit = whole(fields.limit);
      return { title: "Answer too large", tone: "warn",
        what: `The machine's answer was larger than this lab reads${limit === null ? "" : ` (${counted.format(limit)} bytes)`}, so it was not read.`,
        next: "Check that both labs run the same version." };
    }
    case "fleet_answer_invalid": {
      const field = text(fields.field, /^[a-z_.]{1,64}$/);
      return { title: "Answer not understood", tone: "warn",
        what: `The machine's answer was not in the form this lab expects${field ? ` (${field})` : ""}.`,
        next: "Check that both labs run the same version. If they do, the machine may be faulty." };
    }
    case "fleet_refused": {
      const machineCode = text(fields.machine_code, CODE);
      const message = typeof fields.machine_message === "string" ? fields.machine_message : "";
      const hint = typeof fields.machine_hint === "string" ? fields.machine_hint : "";
      return { title: "Refused by the machine", tone: "warn",
        what: `The machine refused the request${machineCode ? ` (its code: ${machineCode})` : ""}.`,
        next: (machineCode && MACHINE_CODES[machineCode]) || `Read what ${machineName} said above; the person at that machine may need to act.`,
        quote: { code: machineCode ?? "", message, hint } };
    }
    case "fleet_busy_here": {
      // fleet/addresses.py MAX_LOOKUPS_IN_FLIGHT: names whose lookups have not answered.
      const names = fields.waiting_on === "names" ? whole(fields.limit) : null;
      return { title: "Too many requests here", tone: "warn",
        what: names !== null
          ? `This lab is already waiting on ${names} machine names to be found, the most it looks up at once, so the machine was not asked.`
          : `This lab is already waiting on ${MAX_EXCHANGES} answers from machines, the most it waits on at once, so the machine was not asked.`,
        next: "Try again in a moment." };
    }
    case "fleet_request_too_large": {
      const bytes = whole(fields.bytes);
      const limit = whole(fields.limit);
      return { title: "Too large to send", tone: "warn",
        what: bytes !== null && limit !== null
          ? `What would be sent is ${counted.format(bytes)} bytes; a machine accepts at most ${counted.format(limit)}.`
          : "What would be sent is larger than a machine accepts.",
        next: "Nothing was sent. Send something smaller." };
    }
    case "fleet_address": {
      const problem = text(fields.problem, CODE);
      const [what, next] = (problem && ADDRESS[problem]) || ["That is not an address the lab can use.", FORM];
      return { title: "Address not usable", tone: "warn", what, next, field: "address" };
    }
    case "fleet_address_refused": {
      const rule = text(fields.rule, CODE);
      const where = rule && RULES[rule];
      return { title: "Address refused", tone: "warn",
        what: where ? `That address leads to ${where}, which the lab does not connect to.` : "The lab does not connect to that address.",
        next: "Use the address of the other machine's lab.", field: "address" };
    }
    case "fleet_key_format":
      return { title: "Not a key", tone: "warn", what: "That is not a fleet key.",
        next: "Copy the whole key from the machine's fleet-key file: 64 characters, 0 to 9 and a to f.", field: "key" };
    case "fleet_name_needed":
      return { title: "No name", tone: "warn", what: "Give the machine a name.", next: "Any name that helps you tell your machines apart.", field: "name" };
    case "fleet_too_many_machines":
      return { title: "No room", tone: "warn", what: `This lab already holds ${MAX_MACHINES} machines, the most it holds.`,
        next: "Remove a machine you no longer use, then add this one." };
    case "fleet_address_taken":
      return { title: "Already added", tone: "warn", what: "A machine is already added at this address.",
        next: "If a different machine answers there now, remove the old one first, then add this one.", field: "address" };
    case "fleet_machine_known":
      return { title: "Already added", tone: "warn", what: "This machine is already added: the same identity answered, under another name or address.",
        next: "Each machine is added once. If its address changed, remove it and add it again." };
    case "fleet_own_lab":
      return { title: "This lab", tone: "warn", what: "That address leads back to this lab.",
        next: "Add the address of another lab, started with fleet access on.", field: "address" };
    case "fleet_machine_unknown":
      return { title: "Not found", tone: "warn", what: "This lab has no machine with that identity; it may have been removed.",
        next: "The list shows the machines this lab holds now." };
    case "unsafe_fleet_store":
      return { title: "Record not safe", tone: "danger",
        what: "The lab could not safely open its record of machines (the fleet folder in its data folder).",
        next: "The data folder, its fleet folder and the folders and files in it must be yours, and other users must not be able to write to them. On the lab's computer, run this, then try again. If a key file in fleet/keys was changed, remove that machine and add it again.",
        command: dataDir ? `chmod go-w ${quoted(dataDir)} && chmod -R go-w ${quoted(`${dataDir}/fleet`)}`
          : "chmod go-w <the lab's data folder> && chmod -R go-w <the lab's data folder>/fleet" };
    // ------------------------------------------------ sending a run (send.py, client.py)
    case "fleet_send_changed":
      return { title: "Changed since you looked", tone: "warn",
        what: `${nothing}. What would be sent changed after you looked at it: the run, its settings, its data or its private mark, the machine's address or key, or the export this lab made (it is made again after this lab restarts).`,
        next: "Look at what would be sent again, then send it." };
    case "fleet_address_changed": {
      const now = text(fields.kind, CODE);
      const confirmed = text(fields.confirmed, CODE);
      const where = now && confirmed
        ? ` It now leads to ${addressKindWords(now).short}, not to ${addressKindWords(confirmed).short} as when you confirmed.` : "";
      return { title: "Address changed", tone: "warn",
        what: `Nothing more was sent: the machine's address no longer leads to the kind of network you confirmed.${where}`,
        next: "Check the machine's address. Abandon this send, then look at what would be sent again." };
    }
    case "fleet_export_changed":
      return { title: "Export changed", tone: "warn",
        what: `${nothing}: the dataset export waiting in this lab is not the one you confirmed.`,
        next: "Abandon this send, then look at what would be sent again." };
    case "fleet_preview_expired":
      return { title: "Too old to send", tone: "warn",
        what: "Nothing was sent: what you looked at was listed more than 10 minutes ago.",
        next: "Look at what would be sent again, then send it." };
    case "fleet_data_needed":
      return { title: "Data needed", tone: "warn",
        what: `Nothing was sent: ${machineName} does not hold this run's data, and a run there needs it.`,
        next: "Tick the box to send the data listed, or choose another machine." };
    case "private_dataset":
      return { title: "Private data not confirmed", tone: "warn",
        what: `Nothing was sent: the data is private, and private data leaves this computer only when you confirm it for that send.`,
        next: `Tick the box to send this private data to ${machineName} without encryption, if you mean to, then send.` };
    case "fleet_private_resend":
      return { title: "Private data not sent again", tone: "warn",
        what: `${machineName} no longer holds the private data it was sent. Nothing was sent again: this lab sends private data only when you confirm it.`,
        next: "To send it again, look at what would be sent and confirm the private data again." };
    case "fleet_data_lost":
      return { title: "Data lost there", tone: "warn",
        what: `${machineName} lost the data it was sent, again after it was sent once more, so the send stopped.`,
        next: `Check ${machineName} (its Datasets screen and free disk), then look at what would be sent again.` };
    case "fleet_data_gone":
      return { title: "Data gone there", tone: "warn",
        what: `${machineName} no longer holds this run's data, which it held when you looked. Nothing was sent: you had not chosen to send the data.`,
        next: "Look at what would be sent again; the data will be listed to send." };
    case "fleet_data_mismatch":
      return { title: "Data refused", tone: "danger",
        what: `The text ${machineName} built differs from the text here, so it was deleted there and nothing will train on it.`,
        next: "Look at what would be sent again and send it once more. If it happens again, the two labs may read datasets differently: compare their versions." };
    case "fleet_dataset_failed":
      return { title: "Dataset not built", tone: "warn",
        what: `${machineName} could not build the dataset it was sent.`,
        next: `Look at that machine's Datasets screen for why, then look at what would be sent again.` };
    case "fleet_data_too_large": {
      const bytes = whole(fields.bytes);
      const limit = whole(fields.limit);
      return { title: "Too large to send", tone: "warn",
        what: bytes !== null && limit !== null
          ? `The dataset is ${counted.format(bytes)} bytes; at most ${counted.format(limit)} can be sent.`
          : "The dataset is larger than a machine accepts.",
        next: "Nothing was sent. Send a run on a smaller dataset: the larger split's text must be under 16 MiB, and the whole export (the text three times over) under 64 MiB." };
    }
    case "fleet_run_too_large": {
      // This lab's own check of a machine's limits on sent runs (run_limits.py), in its words.
      const said = options.serverWords;
      return { title: "Too large for that machine", tone: "warn",
        what: `${nothing}. ${said?.message ?? "The run is larger than a machine takes from a control lab."}`,
        next: said?.hint || "Send a smaller run." };
    }
    case "fleet_kind_unsupported":
      return { title: "Not sendable", tone: "warn",
        what: "Only an ordinary GPT run can be sent to a machine; a lesson, fine-tuning or Tiny laboratory run cannot.",
        next: "Send the settings of a GPT run made on the Train screen." };
    case "fleet_data_unrecorded":
      return { title: "Data not recorded", tone: "warn",
        what: "This run was made before runs recorded exactly what they trained on, so the lab cannot tell the machine which data to use.",
        next: "Make a new run with the same settings, then send that run." };
    case "fleet_data_changed":
      return { title: "Data changed", tone: "warn",
        what: "The dataset or tokeniser this run trained on is no longer exactly what it was, so a run there would not train on the same data.",
        next: "Make a new run here on the data as it is now, then send that run." };
    case "fleet_device_unavailable":
      return { title: "Device not reported", tone: "warn",
        what: `${machineName} did not report that device.`,
        next: "Choose auto or one of the devices listed." };
    case "fleet_send_busy":
      return { title: "Already asking", tone: "warn",
        what: "This send is already being taken a step further.",
        next: "Wait a moment; the page asks again." };
    case "fleet_send_confirmed":
      return { title: "Already sent", tone: "warn",
        what: "This send was already confirmed or has ended.",
        next: "Follow it below, or look at what would be sent again for a new send." };
    case "fleet_send_unknown":
      return { title: "Send not found", tone: "warn",
        what: "This lab has no send with that id; it may have been cleared.",
        next: "Look at what would be sent again for a new send." };
    case "fleet_send_done":
      return { title: "Already queued", tone: "ok",
        what: `This send is done: the run is queued on ${machineName}.`,
        next: "Stop the run from its page if you no longer want it." };
    // ------------------------------------------------ a copy of a run on a machine (remote_runs.py)
    case "fleet_run_deleted":
      return { title: "Deleted there", tone: "warn",
        what: `The person at ${machineName} deleted this run. The copy here stays as it was last fetched.`,
        next: "Keep the copy to compare, or forget it." };
    case "fleet_not_yours":
      return { title: "Not this lab's run", tone: "danger",
        what: `${machineName} answered that this run is not one this lab sent, so it gives this lab nothing about it. The machine at that address may have been set up again.`,
        next: "Check the machine on the Machines screen. The copy here stays as it was last fetched; forget it if you no longer need it." };
    case "fleet_remote_run_busy":
      return { title: "Already asking", tone: "warn",
        what: "This copy is already being updated by another request.",
        next: "Wait a moment; the page asks again." };
    case "fleet_remote_run_unknown":
      return { title: "No copy", tone: "warn",
        what: "This lab has no record of that run sent to that machine; it may have been forgotten.",
        next: "Runs lists the copies this lab keeps." };
    case "fleet_machine_removed":
      return { title: "Machine removed", tone: "warn",
        what: `${machineName} was removed from this lab, so the lab no longer asks it anything. The copy here stays as it was last fetched.`,
        next: "Add the machine again on Machines to follow the run, or forget this copy." };
    case "disk_low":
      return { title: "Disk low here", tone: "warn",
        what: "This computer's disk is nearly full, so the copy was not added to.",
        next: "Free some space (Storage lists what each part of the lab takes), then fetch the latest again." };
    default: {
      const words = options.serverWords;
      return { title: "Could not check", tone: "warn", what: words?.message ?? "Something went wrong.", next: words?.hint ?? "Try again." };
    }
  }
}
