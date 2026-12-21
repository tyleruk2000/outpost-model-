from modellab.errors import LabError
from modellab.fleet import received, send
from test_fleet_send import advance_until_ended, confirm, make_run, pair, preview, send_run  # noqa: F401


def test_data_the_machine_said_it_held_is_never_sent_when_it_then_says_it_lost_it(pair):
    """A machine that answered `have` (both held) and then refuses the run with
    `fleet_data_missing` gets nothing: the person never confirmed sending that data."""
    run_id = make_run(pair.control)
    assert send_run(pair, run_id)["state"] == "done"  # the machine now holds the data
    shown = preview(pair, run_id).json()
    assert shown["needs"] == {"dataset": False, "tokeniser": False}
    assert confirm(pair, shown).status_code == 200
    pair.seen.clear()
    original = received.admit

    def lost(*args, **kwargs):
        raise LabError("fleet_data_missing", "No ready dataset.", "Send it.", status=409)

    received.admit = lost
    try:
        done = advance_until_ended(pair, shown["request_id"])
    finally:
        received.admit = original
    assert done["state"] == "refused" and done["error"]["code"] == "fleet_data_gone"
    assert pair.exchanges() == ["POST runs"]
    assert done.get("resends", 0) == 0
