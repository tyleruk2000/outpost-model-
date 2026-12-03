"""One explicitly authorised disposable tiny guard check; never product activation."""
from pathlib import Path
import hashlib
import json
import sys
import time

ROOT = Path('/private/tmp/gpt2-product-task2-fix1')
sys.path[:0] = [str(ROOT/'server'), str(ROOT/'examples/standard_tools')]
from modellab.fine_tuning.gpt2_assets import ProductAssetReceipt, construct_owned, cleanup_owned, worker_unsettled, CleanupUnconfirmed
from gpt2_product.supervision import ProductWorker, checked_sources, POLICY_PATH

SOURCE = Path('/private/tmp/gpt2-product-task2-native-evidence/base')
OUTPUT = Path('/private/tmp/gpt2-task2-fix1-native-evidence')

class IsolatedProbeLease:
    def __init__(self): self.owners = []; self.released = False
    def assert_active(self):
        if self.released: raise ValueError('probe lease released')
    def register_owner(self, worker, settled_callback):
        self.assert_active(); self.owners.append((worker, settled_callback))
    def confirm_teardown(self):
        if any(not callback() for _, callback in self.owners):
            raise RuntimeError('probe owner teardown unconfirmed')


def inventory():
    result = {}
    for path in SOURCE.iterdir():
        with path.open('rb') as stream:
            result[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def main():
    OUTPUT.mkdir(mode=0o700)
    job_parent = OUTPUT/'work'; job_parent.mkdir(mode=0o700)
    before = inventory()
    source_revision = checked_sources()
    worker = None
    lease = IsolatedProbeLease()
    try:
        with ProductAssetReceipt(SOURCE, lambda:None) as receipt:
            worker = construct_owned(ProductWorker, receipt, job_parent=job_parent,
                                     lease=lease, check_stop=lambda:None)
            probe = worker.probe
            inspection = worker.command('inspect', {})
            preflight = worker.command('preflight', {})
            closed = worker.close()
            assert not worker_unsettled(worker) and worker.process.poll() == 0
            assert worker._failure is None
            lease.confirm_teardown()
            result = dict(worker_source_revision=source_revision,
                policy_sha256=hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest(),
                probe=probe, inspection=inspection, preflight=preflight, close=closed,
                supervisor=json.loads((worker.job/'supervisor.json').read_text()),
                originals_before=before, originals_after=inventory(),
                activation_mode='unavailable_fake_lease_probe_only', actual_shared_scheduler=False)
            assert result['originals_before'] == result['originals_after']
            assert checked_sources() == source_revision
            assert preflight['finite_logits'] is True and preflight['finite_loss'] is True and preflight['updates'] == 0
            (OUTPUT/'result.json').write_text(json.dumps(result, indent=2))
            print(json.dumps({'success':True, 'source_revision':source_revision, 'exit':worker.process.returncode,
                'guard':probe['guard'], 'sampled_rss':worker._rss_peak, 'result':str(OUTPUT/'result.json')}))
    except CleanupUnconfirmed as error:
        worker = error.worker
        raise
    finally:
        if worker is not None:
            while True:
                try:
                    cleanup_owned(worker)
                except CleanupUnconfirmed:
                    time.sleep(.25)
                    continue
                break
        lease.confirm_teardown()
        lease.released = True

if __name__ == '__main__': main()
