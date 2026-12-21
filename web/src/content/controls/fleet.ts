/**
 * Machines (the control lab's fleet): the add form and each machine's Check and Remove.
 * Written from `server/modellab/fleet/controller_routes.py`, `machines.py`,
 * `addresses.py`, `client.py` and `deletion_fleet_kinds.py`, and the screen files named
 * in `source`.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const fleetControls = {
  "fleet.add.name": {
    kind: "setting",
    label: "Name",
    short: "What this lab calls the machine in its list. It is kept only here; the machine reports its own name separately, which the card shows as \"It calls itself\".",
    choices: [
      ["Any name", "Shown on the machine's card and in its Check and Remove buttons."],
      ["Left empty", "Refused with \"Give the machine a name.\" before anything is sent."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the form never suggests a name, so you choose one that tells your machines apart.`,
    range: "Up to 80 characters; the server removes control and direction-changing characters and cuts the rest at 80 (server/modellab/fleet/machines.py NAME_LIMIT). Two machines may share a name; each is told apart by its identity.",
    term: null,
    noTermReason: "A label you choose for your own list has no wider name.",
    notMeasured: "A label, not an amount.",
    source: "web/src/features/fleet/AddMachine.tsx submit; server/modellab/fleet/controller_routes.py add_machine; server/modellab/fleet/machines.py NAME_LIMIT",
  },
  "fleet.add.address": {
    kind: "setting",
    label: "Address",
    short: "Where this lab connects to reach the machine's lab: http://, a host name or IP address, a colon and the port. The lab connects there when you add the machine, when you open Machines and every 10 seconds while that screen is in view, and when you press Check.",
    choices: [
      ["http://name:port", "Accepted, for example http://192.168.1.20:8321, http://desk.local:8321 or http://[fd00::1]:8321. The name is looked up at each connection."],
      ["https://, a path, a user, a query or no port", "Refused before any connection, with what is wrong."],
      ["A refused address", "Link-local, multicast, broadcast, unspecified and cloud metadata addresses, and this lab's own port on this computer, are refused before any connection."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the field shows http://192.168.1.20:8321 as an example only.`,
    range: "At most 300 characters, written as http://host:port with a port from 1 to 65535 (server/modellab/fleet/addresses.py parse_address). An IPv4 address must be four numbers from 0 to 255; an IPv6 address goes in brackets. A name that resolves to a refused address is refused as a whole (resolve). One machine per address: a second add at the same address is refused.",
    term: null,
    noTermReason: "The lab's own form of address (scheme, host and port only) has no single wider name.",
    notMeasured: "An address, not an amount.",
    source: "web/src/features/fleet/AddMachine.tsx submit; server/modellab/fleet/addresses.py parse_address, resolve; server/modellab/fleet/machines.py check_room",
  },
  "fleet.add.key": {
    kind: "setting",
    label: "Fleet key",
    short: "The other machine's secret, from the file fleet-key in its data folder. This lab signs each request with it and checks each answer with it; the key itself is never sent across the network.",
    choices: [
      ["The machine's key", "The machine answers the signed hello, and this lab keeps the key in its own data folder, readable only by its owner, to sign every later request to that machine."],
      ["Any other key", "The machine refuses the request; nothing is stored."],
      ["Not 64 characters of 0 to 9 and a to f", "Refused with \"That is not a fleet key.\" before anything is sent."],
    ],
    defaultValue: "Empty",
    defaultWhy: `${NO_REASON} Observed, not a reason: the key is never filled in; it is read on the other computer with the command its start-up lines print.`,
    range: "Exactly 64 lowercase hex characters; spaces or a line end around it are ignored (server/modellab/fleet/controller_routes.py _key). The field is emptied as soon as the add finishes or fails. After an add, only the key's short id (the first 12 hex characters of its SHA-256) is shown.",
    term: "Fleet key",
    notMeasured: "A secret to type, not an amount.",
    source: "web/src/features/fleet/AddMachine.tsx AddMachine, forgetKey; server/modellab/fleet/controller_routes.py _key; server/modellab/fleet/machines.py add, key",
    technical: "The key is sent once, in the body of POST /api/fleet/machines on this lab's own address, and stored as fleet/keys/<identity>.key with permissions 0600. Neither the page nor any answer, log line or error holds it afterwards. Whoever holds it can use the machine's fleet access.",
  },
  "fleet.add.add": {
    kind: "action",
    label: "Add the machine",
    does: "Checks the address, sends the machine one signed hello and, if it answers signed with the key, keeps the machine with its identity pinned.",
    undo: "Remove the machine on its card. Nothing on the machine changes either way.",
    connectsOut: "Yes: the address you typed, once, for the hello.",
    source: "web/src/features/fleet/AddMachine.tsx submit; server/modellab/fleet/controller_routes.py add, add_machine; server/modellab/fleet/client.py FleetClient",
  },
  "fleet.machine.check": {
    kind: "action",
    label: "Check",
    does: "Asks the machine once what it is and what it is doing (a signed hello, then status), and keeps what it said with the time.",
    undo: "Nothing to undo: it only reads, and the machine changes nothing.",
    connectsOut: "Yes: that machine's address, once for each press.",
    source: "web/src/features/fleet/MachineCard.tsx check; server/modellab/fleet/controller_routes.py check_machine; server/modellab/fleet/machines.py remember",
  },
  "fleet.machine.remove_ask": {
    kind: "action",
    label: "Remove",
    does: "Lists what removing the machine would delete here, measured now. Nothing changes until you confirm.",
    undo: "Close the list with Keep it.",
    connectsOut: false,
    source: "web/src/features/fleet/MachineCard.tsx MachineCard; server/modellab/deletion_fleet_kinds.py _machine_listing",
  },
  "fleet.machine.remove": {
    kind: "action",
    label: "Remove the machine",
    does: "Deletes this lab's record of the machine and its copy of the machine's key. Nothing on the machine changes.",
    undo: "Add the machine again with its key.",
    connectsOut: false,
    source: "web/src/features/fleet/MachineCard.tsx MachineCard; server/modellab/deletion_fleet_kinds.py _machine_listing, _machine_lock",
  },
} as const satisfies Record<string, ControlExplanation>;
