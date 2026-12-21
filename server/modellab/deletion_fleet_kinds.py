"""Deletable fleet records, registered with `modellab.deletion`.

`fleet-machine`: a machine added to this control lab, its record
(`fleet/machines/<identity>.json`) and its key (`fleet/keys/<identity>.key`), removed
together under the registry's lock (`fleet.machines.lock`), so an add or a check cannot
change them between the preview's listing and the removal. Nothing on the machine
changes: its runs, data and key stay there. The copies of runs sent to it
(`fleet/runs/<identity>/`) are not removed with it: they are the person's results, each
forgotten on its own, and they stay readable, marked as from a removed machine.

`fleet-remote-run` (id `<machine identity>-<run id>`): the copy of a run sent to a
machine, as fetched (`fleet/runs/<identity>/<run id>/`), removed under that run's lock
so a fetch cannot write into it meanwhile. Only the copy goes: the run stays on the
machine and is not stopped, and its listing says so.
"""

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError
from modellab.fleet import machines, protocol, remote_runs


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


def _remote_listing(state, item_id: str) -> list[Item]:
    machine, run_id = remote_runs.split_deletion_id(item_id)
    try:
        shown = remote_runs.get(state.data_dir, machine, run_id)
    except LabError as error:
        if error.code == "fleet_remote_run_unknown":
            raise LabError("deletion_not_found", "There is no copy of that run to forget.",
                           "Refresh the list of runs sent to other machines.", status=404) from None
        raise
    name = shown["machine_name"]
    return [Item("remote run copy", item_id,
                 f"Copy of run {run_id} as fetched from “{name}”. The run stays on “{name}” and is not stopped.",
                 (remote_runs.FLEET, remote_runs.RUNS, machine, run_id))]


def _remote_lock(state, item_id: str):
    machine, run_id = remote_runs.split_deletion_id(item_id)
    return remote_runs.run_lock(state.data_dir, machine, run_id)


register(Kind("fleet-remote-run", "copy of a remote run", _remote_listing, lock=_remote_lock,
              staging=((remote_runs.FLEET, remote_runs.RUNS, "*"),)))
