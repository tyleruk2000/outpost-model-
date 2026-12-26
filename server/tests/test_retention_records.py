"""A save whose ownership record was interrupted: shown in the preview, finished on request (lab-hhq.17).

The lab writes a `.pending` marker, then the record, then retires the marker. A stop
between the two leaves a complete save whose record still has its marker, and the
preview then treats the whole run as moving. "Finish the save records" completes the
record only when the save is still exactly the file the record describes, and never
removes or changes a saved file.
"""
import hashlib

from modellab.training.retention import publication as retention_publication
from test_retention_apply import finished_run
from test_retention_preview import LIMIT, managed_root, running_lab  # noqa: F401


def digests(folder):
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("step_*.pt")}


def interrupt_record(local, format, step):
    """Put back the marker exactly as an interrupted save leaves it: its digest of the record."""
    receipts = local / ".checkpoint-retention" / "receipts"
    record = receipts / f"{format}-{step}.settled"
    marker = receipts / f"{format}-{step}.pending"
    marker.write_bytes(record.read_bytes())
    return receipts, marker


def preview(client, run_id):
    reply = client.post(f"/api/runs/{run_id}/retention/preview", json={})
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_an_interrupted_record_is_shown_and_finished_without_touching_a_save(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        assert preview(lab.client, run_id)["unfinished_records"] == []
        before = digests(owner)
        _, marker = interrupt_record(local, "checkpoint", 3)
        assert retention_publication.registered_local(local, "checkpoint", 3) is None
        shown = preview(lab.client, run_id)
        assert shown["unfinished_records"] == [{"format": "checkpoint", "step": 3}]
        assert shown["placement"] == "moving"

        reply = lab.client.post(f"/api/runs/{run_id}/retention/finish-records")
        assert reply.status_code == 200, reply.text
        assert reply.json() == {"finished": [{"format": "checkpoint", "step": 3}], "left": []}
        assert not marker.exists()
        assert retention_publication.registered_local(local, "checkpoint", 3) is not None
        assert digests(owner) == before
        after = preview(lab.client, run_id)
        assert after["unfinished_records"] == [] and after["placement"] != "moving"

        again = lab.client.post(f"/api/runs/{run_id}/retention/finish-records")
        assert again.status_code == 409 and again.json()["error"]["code"] == "retention_no_unfinished_records"


def test_a_record_that_no_longer_matches_is_left_with_its_marker(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        before = digests(owner)
        receipts, marker = interrupt_record(local, "snapshot", 2)
        marker.write_text('"' + "0" * 64 + '"')  # a marker for some other record
        reply = lab.client.post(f"/api/runs/{run_id}/retention/finish-records")
        assert reply.status_code == 200, reply.text
        assert reply.json() == {"finished": [], "left": [{"format": "snapshot", "step": 2}]}
        assert marker.exists() and digests(owner) == before
        assert preview(lab.client, run_id)["unfinished_records"] == [{"format": "snapshot", "step": 2}]


def test_an_unenrolled_lab_is_refused(tmp_path):
    with running_lab(tmp_path / "data") as lab:
        run = lab.app.state.worker.store.create("gpt", {})
        reply = lab.client.post(f"/api/runs/{run.id}/retention/finish-records")
        assert reply.status_code == 409 and reply.json()["error"]["code"] == "retention_not_enrolled"
