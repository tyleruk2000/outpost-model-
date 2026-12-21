"""Deletable fleet records, registered with `modellab.deletion`.

`fleet-machine`: a machine added to this control lab, its record
(`fleet/machines/<identity>.json`) and its key (`fleet/keys/<identity>.key`), removed
together under the registry's lock (`fleet.machines.lock`), so an add or a check cannot
change them between the preview's listing and the removal. Nothing on the machine
changes: its runs, data and key stay there.
"""

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError
from modellab.fleet import machines, protocol


def _unknown(machine: str) -> LabError:
    return LabError("deletion_not_found", "There is no machine with that identity to remove.",
                    "Refresh the list of machines.", status=404)


def _machine_listing(state, machine: str) -> list[Item]:
    if protocol.IDENTITY.fullmatch(machine) is None:
        raise _unknown(machine)
    has_record, has_key, name = machines.names(state.data_dir, machine)
    items = []
    if has_record:
        items.append(Item("machine", machine, f"Machine “{name}”",
                          (machines.FLEET, machines.MACHINES, f"{machine}.json")))
    if has_key:
        items.append(Item("machine key", machine, f"Fleet key of “{name}”",
                          (machines.FLEET, machines.KEYS, f"{machine}.key")))
    if not items:
        raise _unknown(machine)
    return items


def _machine_lock(state, machine: str):
    return machines.lock(state.data_dir)


register(Kind("fleet-machine", "machine", _machine_listing, lock=_machine_lock,
              staging=((machines.FLEET, machines.MACHINES), (machines.FLEET, machines.KEYS))))
