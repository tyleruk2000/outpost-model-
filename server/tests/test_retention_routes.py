"""Propose and apply through HTTP: enrolment, Host and Origin, bounded bodies, no-store and no paths."""
import pytest

from test_retention_apply import POLICY, finished_run, saves
from test_retention_preview import LIMIT, managed_root, native, tree  # noqa: F401


def post(lab, run_id, action, body, **headers):
    return lab.client.post(f"/api/runs/{run_id}/retention/{action}", json=body, headers=headers)


def test_an_unenrolled_lab_refuses_propose_and_apply_and_keeps_preview(lab):
    run_id = native(lab)
    before = tree(lab.data_dir)
    for action, body in (("propose", {"policy": LIMIT}), ("apply", {"token": "a" * 32})):
        response = post(lab, run_id, action, body)
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "retention_not_enrolled"
        assert response.headers["Cache-Control"] == "no-store"
    shown = post(lab, run_id, "preview", {"policy": LIMIT})
    assert shown.status_code == 200
    # The screen says the feature is not switched on, rather than offering a button that would fail.
    assert shown.json()["enrolled"] is False
    assert tree(lab.data_dir) == before


def test_an_enrolled_lab_says_so_in_preview_and_propose(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        assert post(lab, run_id, "preview", {}).json()["enrolled"] is True
        assert post(lab, run_id, "propose", {"policy": LIMIT}).json()["preview"]["enrolled"] is True


def test_propose_then_apply_once_without_paths_or_versions(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        sizes = {step: (owner / "snapshots" / f"step_{step}.pt").stat().st_size for step in (1, 2)}
        before = tree(managed_root)
        proposed = post(lab, run_id, "propose", {"policy": LIMIT})
        assert proposed.status_code == 200, proposed.text
        assert proposed.headers["Cache-Control"] == "no-store"
        body = proposed.json()
        assert tree(managed_root) == before
        assert body["expires_in_seconds"] == 60 and len(body["token"]) == 32
        assert {(row["format"], row["step"]) for row in body["preview"]["entries"] if row["would_remove"]} == {
            ("snapshot", 1), ("snapshot", 2)}
        for text in (proposed.text,):
            assert str(managed_root) not in text and "version\"" not in text.replace("\"version\":1", "")
        applied = post(lab, run_id, "apply", {"token": body["token"]})
        assert applied.status_code == 200, applied.text
        assert applied.headers["Cache-Control"] == "no-store"
        result = applied.json()
        assert result["stopped"] is None and result["not_removed"] == []
        assert {(row["step"], row["bytes"]) for row in result["removed"]} == set(sizes.items())
        assert result["removed_bytes"] == sum(sizes.values())
        assert result["policy"] == LIMIT
        assert str(managed_root) not in applied.text
        assert not any(name.startswith("snapshots/") for name in saves(owner))
        again = post(lab, run_id, "apply", {"token": body["token"]})
        assert again.status_code == 409 and again.json()["error"]["code"] == "retention_confirmation_changed"


@pytest.mark.parametrize("headers", [{"Origin": "http://elsewhere.example"}, {"Origin": "http://testserver:9999"},
                                     {"Host": "elsewhere.example"}])
def test_a_foreign_origin_or_host_cannot_propose_or_apply(managed_root, tmp_path, headers):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        token = post(lab, run_id, "propose", {"policy": LIMIT}).json()["token"]
        before = tree(managed_root)
        for action, body in (("propose", {"policy": LIMIT}), ("apply", {"token": token})):
            response = post(lab, run_id, action, body, **headers)
            assert response.status_code in (400, 403), response.text
            assert response.json()["error"]["code"] in ("bad_origin", "bad_host")
        assert tree(managed_root) == before
        # The refused request did not consume the token.
        assert post(lab, run_id, "apply", {"token": token}).status_code == 200


def test_bounded_and_strict_bodies(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        before = tree(managed_root)
        large = post(lab, run_id, "apply", {"token": "a" * 2000})
        assert large.status_code == 413
        extra = post(lab, run_id, "apply", {"token": "a" * 32, "removals": [1]})
        assert extra.status_code == 422 or extra.json()["error"]["code"] == "invalid_request"
        missing = post(lab, run_id, "propose", {})
        assert missing.json()["error"]["code"] == "invalid_request"
        assert tree(managed_root) == before
