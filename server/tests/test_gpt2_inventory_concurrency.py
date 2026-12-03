"""Independent directory cursors preserve concurrent held receipt checks."""
import os
import threading
import pytest
from modellab.fine_tuning.gpt2_assets import ProductAssetReceipt,bounded_names


def test_concurrent_receipt_rechecks_have_independent_directory_cursors(tmp_path,monkeypatch):
    for name in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json'):
        (tmp_path/name).write_bytes(b'{}')
    with ProductAssetReceipt(tmp_path,lambda:None) as receipt:
        original=os.scandir;ready=threading.Event();release=threading.Event();errors=[]
        class Paused:
            def __init__(self,fd):self.inner=original(fd);self.first=True
            def __enter__(self):return self
            def __exit__(self,*args):self.inner.close()
            def __iter__(self):return self
            def __next__(self):
                item=next(self.inner)
                if threading.current_thread().name=='first' and self.first:
                    self.first=False;ready.set()
                    if not release.wait(5):raise TimeoutError('Test interleaving timed out')
                return item
        monkeypatch.setattr(os,'scandir',Paused)
        def check():
            try:receipt.recheck(lambda:None)
            except BaseException as error:errors.append(error)
        first=threading.Thread(target=check,name='first');second=threading.Thread(target=check,name='second')
        first.start()
        try:
            assert ready.wait(5);second.start();second.join(5)
        finally:
            release.set();first.join(5)
            if second.ident is not None:second.join(5)
        assert not first.is_alive() and not second.is_alive()
        assert errors==[]


def test_inventory_mutation_still_refuses(tmp_path):
    for name in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json'):
        (tmp_path/name).write_bytes(b'{}')
    with ProductAssetReceipt(tmp_path,lambda:None) as receipt:
        (tmp_path/'generation_config.json').write_bytes(b'{}')
        with pytest.raises(ValueError,match='inventory changed'):receipt.recheck(lambda:None)


@pytest.mark.parametrize('failure',['cap','scan'])
def test_independent_cursor_closes_on_error(tmp_path,monkeypatch,failure):
    (tmp_path/'entry').write_bytes(b'x');anchor=os.open(tmp_path,os.O_RDONLY|os.O_DIRECTORY)
    original=os.open;opened=[]
    def capture(*args,**kwargs):
        fd=original(*args,**kwargs);opened.append(fd);return fd
    monkeypatch.setattr(os,'open',capture)
    if failure=='scan':
        def fail(_):raise RuntimeError('Injected scan error')
        monkeypatch.setattr(os,'scandir',fail)
    try:
        with pytest.raises((ValueError,RuntimeError)):bounded_names(anchor,0)
        assert len(opened)==1
        with pytest.raises(OSError):os.fstat(opened[0])
        os.fstat(anchor)
    finally:os.close(anchor)
