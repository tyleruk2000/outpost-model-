"""Passive system status treats pairing records it cannot decode as uncertain."""

import pytest

from modellab.recorder import runtime


@pytest.mark.parametrize("bad_record", ["capture-owner.json", ".runtime-owner.json"])
@pytest.mark.parametrize("failure", ["invalid-json", "decoder-limit"])
def test_system_marks_pairing_busy_when_either_record_cannot_be_decoded(lab, monkeypatch, bad_record, failure):
    service = lab.app.state.recorder
    local = service.runtime
    local.capture_root.mkdir(mode=0o700)
    with local._locked():
        local._pair_store()

    def records():
        return {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for directory in (local.state, local.capture_root)
            for path in directory.iterdir() if path.is_file()
        }

    assert lab.client.get("/api/system").json()["activity"]["busy"] is False
    failing_record = next(path for path in records() if path.name == bad_record)
    if failure == "invalid-json":
        failing_record.write_bytes(b"{incomplete")
    before = records()
    owner = service._owner
    read = runtime._read
    failures = []

    def fail_on_record(path, *, limit=runtime.LIMIT):
        if path == failing_record:
            assert limit == 4096
            failures.append(path)
            raise RecursionError("simulated pairing decoder limit")
        return read(path, limit=limit)

    def unexpected(*args, **kwargs):
        pytest.fail("Passive system status tried to recover or use Docker")

    if failure == "decoder-limit":
        monkeypatch.setattr(runtime, "_read", fail_on_record)
    monkeypatch.setattr(local, "recover", unexpected)
    monkeypatch.setattr(local, "_docker", unexpected)
    for _ in range(2):
        response = lab.client.get("/api/system")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["activity"]["busy"] is True
    if failure == "decoder-limit":
        assert failures == [failing_record, failing_record]
    assert service._owner == owner and service.cleanup_error is None
    assert records() == before
