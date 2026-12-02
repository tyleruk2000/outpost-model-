import asyncio
import uuid

import pytest


def test_supervisor_expires_a_paused_session_and_refuses_a_second(tmp_path):
    from modellab.coding_laboratory.supervisor import Supervisor
    from modellab.coding_laboratory.ownership import Ownership
    from test_coding_runner_ownership import Engine

    async def check():
        engine = Engine()
        with Ownership(tmp_path / "journal", engine) as owner:
            command = ["docker", "--host", "unix:///test.sock", "--config", str(tmp_path)]
            server = Supervisor(owner, lambda: asyncio.sleep(0, result=command), lifetime=0.1)
            first = str(uuid.uuid4())
            result = await server.create(first)
            assert result["id"] == "c"*64
            with pytest.raises(RuntimeError):
                await server.create(str(uuid.uuid4()))
            await asyncio.sleep(0.2)
            assert engine.removed == ["c"*64]
            with pytest.raises(RuntimeError):
                await server.close_session(str(uuid.uuid4()))
            assert not owner.pending
    asyncio.run(check())
