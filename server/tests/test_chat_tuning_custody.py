"""Real harmless children at constructor failures; no model or native guard claim."""
import fcntl
import hashlib
import io
import os
import subprocess
import sys
from types import SimpleNamespace
import pytest
from modellab.tuning import chat_evaluation as e, chat_device_probe as d, chat_process as p, chat_lesson_contract as c
from prerequisites import needs_measured_mac, needs_optional_runtime

@pytest.fixture
def injected_lifecycle(tmp_path,monkeypatch):
    children=[];workers=[];attempts=[];original_popen=subprocess.Popen
    identity=c.RunIdentity.model_validate(c.contract_examples()['comparison']['identity'])
    saved=SimpleNamespace(revision=hashlib.sha256(b'x').hexdigest(),handle=SimpleNamespace(open=lambda:io.BytesIO(b'x')),recheck=lambda:None)
    receipt=SimpleNamespace(asset_revision=c.ASSET_REVISION,recheck=lambda *a:None)
    def acquire(self):
        attempts.append(self.arm);fd=os.open(tmp_path/'isolated-slot',os.O_CREAT|os.O_RDWR,0o600)
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:os.close(fd);raise
        self.lock_fd=fd;workers.append(self)
    def spawn(*args,**kwargs):
        child=original_popen([sys.executable,'-c','import time; time.sleep(30)'],**kwargs)
        wait=child.wait
        def unconfirmed(*a,**kw):raise subprocess.TimeoutExpired(child.args,0)
        child.wait=unconfirmed;children.append((child,wait));return child
    def fail_probe(self,*a,**kw):raise RuntimeError('injected original probe failure')
    monkeypatch.setattr(e,'platform_fingerprint',lambda:'a'*64)
    monkeypatch.setattr(e,'checked_identity',lambda *a:identity)
    monkeypatch.setattr(e,'dependency_fingerprint',lambda *a:{'source_revision':p.checked_sources()})
    monkeypatch.setattr(d,'dependency_fingerprint',lambda *a:{'source_revision':p.checked_sources()})
    monkeypatch.setattr(e.EvaluationWorker,'_acquire_model_slot',acquire)
    monkeypatch.setattr(p,'copy_receipt',lambda receipt,destination,*a,**kw:destination.mkdir())
    monkeypatch.setattr(subprocess,'Popen',spawn)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:'Apple M2 Max')
    monkeypatch.setattr(e.EvaluationWorker,'command',fail_probe)
    monkeypatch.setattr(d.DeviceProbe,'command',fail_probe)
    monkeypatch.setattr(p,'signal_owned_group',lambda *a:'ownership_unverified')
    # The constructors refuse to start below 8 GiB of the machine's available
    # memory, and the watchdog stops a child under memory pressure. These tests
    # are about custody, not this Mac's free memory at that moment, so they
    # state the reading (as test_native_pilot_profile does).
    monkeypatch.setattr(p.psutil,'virtual_memory',lambda:SimpleNamespace(available=64*1024**3))
    try:yield receipt,identity,saved,children,attempts
    finally:
        for child,wait in children:
            child.wait=wait
            if child.poll() is None:child.kill()
            child.wait(timeout=3)
        # Finish through the owner: raw close(fd) leaves a stale descriptor on
        # the worker and can race its watchdog after that number is reused.
        for worker in workers:
            worker.abort()
        assert all(worker.lock_fd is None for worker in workers), 'Fixture left stale descriptor custody'
        assert all(worker._watchdog_thread is None or not worker._watchdog_thread.is_alive() for worker in workers)
        # A worker retained by CleanupUnconfirmed never closes its child's pipes;
        # close them here, or the garbage collector frees their numbers during a
        # later test (test_replies_are_read_when_pipe_descriptors_exceed_fd_setsize).
        for child,_ in children:
            for stream in (child.stdin,child.stdout,child.stderr):
                if stream is not None:stream.close()


def assert_recoverable(error,children):
    assert 'unconfirmed' in str(error)
    assert error.worker.process is children[0][0]
    assert error.worker.process.poll() is None
    assert error.__cause__ is not None
    chain=[];current=error
    while current is not None:
        chain.append(str(current));current=current.__cause__ or current.__context__
    assert any('injected original probe failure' in text for text in chain)


@needs_optional_runtime
def test_evaluation_constructor_failure_retains_child_and_never_starts_tuned(injected_lifecycle,tmp_path):
    receipt,identity,saved,children,attempts=injected_lifecycle
    with pytest.raises(RuntimeError) as caught:
        e.evaluate_comparison(receipt,'abcdef123456',identity,saved,job_parent=tmp_path/'jobs')
    assert attempts==['base'] and len(children)==1
    assert_recoverable(caught.value,children)


@needs_measured_mac
@needs_optional_runtime
def test_device_constructor_failure_retains_child(injected_lifecycle,tmp_path):
    receipt,_,_,children,_=injected_lifecycle
    with pytest.raises(RuntimeError) as caught:
        d.check_training_device(receipt,'cpu','a'*64,job_parent=tmp_path/'jobs')
    assert len(children)==1
    assert_recoverable(caught.value,children)


def test_service_factory_failure_propagates_without_next_arm(injected_lifecycle,tmp_path):
    receipt,identity,saved,children,attempts=injected_lifecycle;calls=[]
    marker=RuntimeError('service retains unconfirmed child')
    def factory(*args,**kwargs):calls.append((args,kwargs));raise marker
    with pytest.raises(RuntimeError) as caught:
        e.evaluate_comparison(receipt,'abcdef123456',identity,saved,job_parent=tmp_path/'jobs',worker_factory=factory)
    assert caught.value is marker and len(calls)==1 and not children
    assert calls[0][0][:4]==(receipt,identity,saved,'base')
    with pytest.raises(RuntimeError) as caught:
        d.check_training_device(receipt,'cpu','a'*64,job_parent=tmp_path/'jobs',worker_factory=factory)
    assert caught.value is marker and len(calls)==2 and not children
    assert calls[1][0][:2]==(receipt,'cpu')
