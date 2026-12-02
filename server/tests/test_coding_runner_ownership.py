import asyncio

import pytest


class Engine:
    def __init__(self):
        self.records = {}
        self.identity = "test-engine"
        self.lost = False
        self.removed = []

    async def __call__(self, *args):
        if "info" in args:
            return 0, self.identity
        if "image" in args:
            return 0, "sha256:" + "c"*64
        if "create" in args:
            if self.lost:
                raise TimeoutError
            import json
            name = args[args.index("--name") + 1]
            labels = dict(args[i+1].split("=", 1) for i,v in enumerate(args) if v == "--label")
            rec = {"Id": "c"*64, "Name": "/"+name, "Config": {"Labels": labels}}
            self.records[name] = rec
            return 0, rec["Id"]
        if "inspect" in args:
            import json
            item = next((r for key, r in self.records.items() if args[-1] in {key, r["Id"]}), None)
            return (0, json.dumps(item)) if item else (1, "Error: No such container: "+args[-1])
        if "rm" in args:
            self.removed.append(args[-1])
            self.records.clear()
            return 0, args[-1]
        raise AssertionError(args)


def test_recovery_checks_labels_engine_and_full_id(tmp_path):
    from modellab.coding_laboratory.ownership import Ownership
    async def check():
        engine = Engine()
        command = ["docker", "--host", "unix:///fixture.sock", "--config", str(tmp_path)]
        with Ownership(tmp_path / "state", engine) as journal:
            cid = await journal.create(command)
        with Ownership(tmp_path / "state", engine) as restarted:
            engine.identity = "different"
            with pytest.raises(RuntimeError):
                await restarted.reconcile(command)
            engine.identity = "test-engine"
            labels = next(iter(engine.records.values()))["Config"]["Labels"]
            saved = dict(labels)
            labels.clear()
            with pytest.raises(RuntimeError):
                await restarted.reconcile(command)
            assert not engine.removed
            labels.update(saved)
            await restarted.reconcile(command)
            assert engine.removed == [cid]
            assert not restarted.pending
    asyncio.run(check())


def test_uncertain_create_and_missing_object_block_restart(tmp_path):
    from modellab.coding_laboratory.ownership import Ownership
    async def check():
        engine = Engine()
        engine.lost = True
        command = ["docker", "--host", "unix:///fixture.sock", "--config", str(tmp_path)]
        with Ownership(tmp_path / "state", engine) as journal:
            with pytest.raises(TimeoutError):
                await journal.create(command)
        with Ownership(tmp_path / "state", engine) as restarted:
            with pytest.raises(RuntimeError):
                await restarted.reconcile(command)
            assert restarted.pending
            assert not engine.removed
    asyncio.run(check())


def test_existing_removal_in_progress_is_confirmed_by_inspection(tmp_path):
    from modellab.coding_laboratory.ownership import Ownership

    class Removing(Engine):
        async def __call__(self, *args):
            if "rm" in args:
                self.removed.append(args[-1])
                return 1, "removal already in progress"
            if self.removed and "inspect" in args:
                response = await super().__call__(*args)
                self.records.clear()
                return response
            return await super().__call__(*args)

    async def check():
        engine = Removing()
        command = ["docker", "--host", "unix:///fixture.sock", "--config", str(tmp_path)]
        with Ownership(tmp_path / "state", engine) as owner:
            cid = await owner.create(command)
            await owner.reconcile(command)
            assert engine.removed == [cid]
            assert not owner.pending
    asyncio.run(check())


def test_corrupt_journal_never_supplies_cleanup_arguments(tmp_path):
    import json
    from modellab.coding_laboratory.ownership import Ownership
    async def check():
        engine = Engine()
        command = ["docker", "--host", "unix:///fixture.sock", "--config", str(tmp_path)]
        with Ownership(tmp_path / "state", engine) as journal:
            cid = await journal.create(command)
            record = json.loads(journal.path.read_bytes())
            record["labels"] = {}
            journal.path.write_text(json.dumps(record))
            with pytest.raises(RuntimeError):
                await journal.reconcile(command)
            assert not engine.removed
            assert journal.pending
    asyncio.run(check())


def test_one_launch_remains_on_its_original_engine_between_runs(tmp_path):
    from modellab.coding_laboratory.ownership import Ownership
    async def check():
        engine = Engine()
        cmd = ["docker", "--host", "unix:///fixture.sock", "--config", str(tmp_path)]
        with Ownership(tmp_path / "journal", engine) as journal:
            await journal.create(cmd)
            await journal.reconcile(cmd)
            engine.identity = "different"
            with pytest.raises(RuntimeError):
                await journal.create(cmd)
            assert not engine.records
    asyncio.run(check())


def test_renamed_owned_container_stays_pending_by_immutable_id(tmp_path):
    from modellab.coding_laboratory.ownership import Ownership

    async def check():
        engine = Engine()
        command = ["docker", "--host", "unix:///fixture.sock", "--config", str(tmp_path)]
        with Ownership(tmp_path / "state", engine) as journal:
            cid = await journal.create(command)
            name, record = engine.records.popitem()
            record["Name"] = "/renamed"
            engine.records["renamed"] = record
            with pytest.raises(RuntimeError):
                await journal.reconcile(command)
            assert journal.pending and not engine.removed
            record["Name"] = "/" + name
            engine.records = {name: record}
            await journal.reconcile(command)
            assert engine.removed == [cid]
    asyncio.run(check())
