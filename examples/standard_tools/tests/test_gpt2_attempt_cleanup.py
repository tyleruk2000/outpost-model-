"""Only harmless protocol children; no native/model constructor."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_gpt2_product_supervision import idle_worker

def staged(worker):
    worker.operation={'files':{'preparation':{'name':'preparation.json'},'restore':{'name':'restore.safetensors'}}}
    (worker.job/'preparation.json').write_bytes(b'input');(worker.job/'restore.safetensors').write_bytes(b'restore')
    (worker.job/'cache').mkdir();(worker.job/'cache'/'scratch').write_bytes(b'scratch')
    (worker.job/'output'/'saved').write_bytes(b'preserve')
    worker._capture_staged_inputs()

def test_reaped_child_cleanup_removes_inputs_cache_preserves_output(tmp_path):
    worker=idle_worker(tmp_path)
    try:
        staged(worker);worker.close()
        assert worker.process.poll()==0
        assert not (worker.job/'preparation.json').exists() and not (worker.job/'restore.safetensors').exists()
        assert not (worker.job/'cache').exists()
        assert (worker.job/'output'/'saved').read_bytes()==b'preserve'
    finally:worker.abort()

def test_live_child_cannot_remove_staged_inputs(tmp_path):
    worker=idle_worker(tmp_path)
    try:
        staged(worker)
        with pytest.raises(RuntimeError):worker._remove_staged_inputs()
        assert (worker.job/'preparation.json').read_bytes()==b'input'
    finally:worker.abort()

def test_replaced_cache_never_deletes_replacement(tmp_path):
    worker=idle_worker(tmp_path)
    try:
        staged(worker);(worker.job/'cache').rename(worker.job/'old-cache')
        (worker.job/'cache').mkdir();(worker.job/'cache'/'keep').write_bytes(b'untouched')
        with pytest.raises(ValueError):worker.close()
        assert (worker.job/'cache'/'keep').read_bytes()==b'untouched'
    finally:
        (worker.job/'cache'/'keep').unlink();(worker.job/'cache').rmdir();(worker.job/'old-cache').rename(worker.job/'cache')
        worker.abort()

def test_receipt_records_aggregate_observations_without_private_paths(tmp_path):
    from types import SimpleNamespace
    worker=idle_worker(tmp_path)
    try:
        worker._attempt_storage=SimpleNamespace(peak_job_bytes=123,peak_temporary_bytes=45,check=lambda:None)
        worker.close()
        import json
        receipt=json.loads((worker.job/'supervisor.json').read_text())
        assert receipt['whole_attempt_peak_job_bytes']==123
        assert receipt['whole_attempt_peak_temporary_bytes']==45
    finally:worker.abort()

def test_cleanup_refuses_unreleased_lock_or_live_watchdog(tmp_path):
    from types import SimpleNamespace
    worker=idle_worker(tmp_path)
    try:
        staged(worker);worker.process.terminate();worker.process.wait()
        worker.lock_fd=123
        with pytest.raises(RuntimeError):worker._remove_staged_inputs()
        worker.lock_fd=None;worker._watchdog_thread=SimpleNamespace(is_alive=lambda:True)
        with pytest.raises(RuntimeError):worker._remove_staged_inputs()
        assert (worker.job/'preparation.json').exists()
    finally:
        worker.lock_fd=None;worker._watchdog_thread=None;worker.abort()
