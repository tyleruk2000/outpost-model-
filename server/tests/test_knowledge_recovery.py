"""A crash leaves a truthful interrupted comparison; startup never regenerates it."""
import pytest
from modellab.knowledge.generation_types import Comparison
from modellab.knowledge.service import KnowledgeService
from modellab.knowledge.types import WorkError


def attempt():
    return Comparison.seal(snapshot_id="a" * 32, search_id="b" * 32, state="failed", private=True,
                           created_at="2026-12-01T00:00:00+00:00", preview={"model": {"kind": "native"}}, arms=(),
                           error=WorkError(code="knowledge_interrupted", message="Interrupted before publication.", hint="Run another comparison."))


def test_crash_recovery_does_not_invent_reply_or_retry_generation(tmp_path):
    from modellab.knowledge.recovery import pending_attempt, recover_attempts
    service = KnowledgeService(tmp_path)
    service.store.register("comparisons", Comparison)
    seed = attempt()
    with pytest.raises(RuntimeError):
        with pending_attempt(service.store, seed):
            raise RuntimeError("simulated process failure")
    assert service.store.catalogue("comparisons", None, 20)["items"] == []
    restarted = KnowledgeService(tmp_path)
    restarted.store.register("comparisons", Comparison)
    recover_attempts(restarted.store)
    saved = restarted.store.load("comparisons", seed.id)
    assert saved.state == "failed" and saved.arms == ()
    assert saved.error.code == "knowledge_interrupted"
    recover_attempts(restarted.store)
    assert len(restarted.store.catalogue("comparisons", None, 20)["items"]) == 1


def test_published_completion_wins_over_crash_journal(tmp_path):
    from modellab.knowledge.recovery import pending_attempt, recover_attempts
    service = KnowledgeService(tmp_path)
    service.store.register("comparisons", Comparison)
    seed = attempt()
    values = seed.model_dump(exclude={"digest", "schema_version"})
    values.update(state="complete", arms=(), error=None)
    complete = Comparison.seal(**values)
    with pytest.raises(RuntimeError):
        with pending_attempt(service.store, seed):
            service.store.save("comparisons", complete)
            raise RuntimeError("crash after publication")
    recover_attempts(service.store)
    assert service.store.load("comparisons", seed.id).state == "complete"


def test_unrecovered_private_intent_counts_storage_and_blocks_deletion(tmp_path):
    from modellab.knowledge.recovery import pending_attempt
    from modellab.errors import LabError
    service = KnowledgeService(tmp_path)
    service.store.register("comparisons", Comparison)
    seed = attempt()
    with pytest.raises(RuntimeError):
        with pending_attempt(service.store, seed):
            raise RuntimeError("disk or process failure")
    assert service.store.disk_bytes() > 0
    with pytest.raises(LabError) as caught:
        service.store.delete("comparisons", seed.id, ())
    assert caught.value.code == "knowledge_recovery_pending"


def test_interrupted_journal_write_does_not_block_unrelated_deletion(tmp_path, monkeypatch):
    from modellab.knowledge import recovery
    from modellab.errors import LabError
    service = KnowledgeService(tmp_path)
    service.store.register("comparisons", Comparison)
    existing, interrupted = attempt(), attempt()
    service.store.save("comparisons", existing)
    write = recovery._write

    def disk_full(folder, name, raw):
        write(folder, name, b"{")
        raise OSError("disk full before journal publication")

    monkeypatch.setattr(recovery, "_write", disk_full)
    with pytest.raises(LabError):
        with recovery.pending_attempt(service.store, interrupted):
            pytest.fail("generation must not start without a durable intent")
    restarted = KnowledgeService(tmp_path)
    restarted.store.register("comparisons", Comparison)
    recovery.recover_attempts(restarted.store)
    restarted.store.delete("comparisons", existing.id, ())
    assert restarted.store.catalogue("comparisons", None, 20)["items"] == []
