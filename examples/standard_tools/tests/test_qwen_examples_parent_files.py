"""Parent held-file tests, no model/process calls."""
import importlib
import os
import pytest
from test_qwen_examples_owned_io import layout


def api():
    try:return importlib.import_module('modellab.fine_tuning.qwen_files')
    except ModuleNotFoundError:pytest.fail('parent checked files missing')


def test_parent_pins_readonly_inputs_builds_opaque_startup_and_reads_bounded_output(layout):
    root,_=layout
    with api().PreparationFiles(root,'prepare-train','12345678-1234-4234-8234-123456789abc',lambda:None) as files:
        assert files.manifest['role']=='prepare-train'
        assert set(files.manifest['fds'])=={'job','input','output','model'}
        assert len(files.pass_fds)==5
        (root/'output'/'preparation.json').write_bytes(b'[]');(root/'output'/'preparation.json').chmod(0o400)
        assert files.read_output('preparation.json',2)==b'[]'
        with pytest.raises(ValueError):files.read_output('preparation.json',1)
    assert files.closed


def test_parent_detects_swapped_ancestor_and_hardlinked_input(layout):
    root,_=layout
    with api().PreparationFiles(root,'prepare-train','12345678-1234-4234-8234-123456789abc',lambda:None) as files:
        os.link(root/'input'/'rows.json',root/'second')
        with pytest.raises(ValueError):files.recheck()
    os.unlink(root/'second');(root/'startup.json').unlink()
    with api().PreparationFiles(root,'prepare-heldout','12345678-1234-4234-8234-123456789abc',lambda:None) as files:
        root.rename(root.with_name('moved'))
        with pytest.raises((ValueError,OSError)):files.recheck()


def test_parent_manifest_is_consumed_by_child_io_without_borrowed_fd_closure(layout):
    root,_=layout
    from qwen_examples.entrypoint import read_startup
    from qwen_examples.owned_io import OwnedIO
    with api().PreparationFiles(root,'prepare-train','12345678-1234-4234-8234-123456789abc',lambda:None) as files:
        manifest=read_startup(files.startup_fd)
        with OwnedIO(manifest,root) as child:
            assert child.read_input('rows.json',1024)==b'[1]'
            child.write_output('preparation.json',b'[]')
            child.write_output('close.json',b'{"status":"closed"}')
        files.recheck()
        assert files.read_output('preparation.json',1024)==b'[]'
        assert files.read_output('close.json',1024)==b'{"status":"closed"}'


@pytest.mark.parametrize('side',['child','parent'])
def test_uncertain_close_never_retries_a_reused_descriptor(layout,monkeypatch,side):
    root,manifest=layout
    from qwen_examples.owned_io import OwnedIO
    owner=OwnedIO(manifest,root) if side=='child' else api().PreparationFiles(root,'prepare-train',manifest['operation_id'],lambda:None)
    target=owner.folders['job']._fd if side=='child' else next(iter(owner.pins.values()))[0]
    original=os.close
    def uncertain(fd):
        original(fd)
        if fd==target:raise OSError('close outcome unknown')
    with monkeypatch.context() as patch:
        patch.setattr(os,'close',uncertain)
        with pytest.raises(OSError):owner.close()
    replacement=os.open(root/'input'/'rows.json',os.O_RDONLY)
    if replacement!=target:
        os.dup2(replacement,target);original(replacement)
    try:
        with pytest.raises(RuntimeError):owner.close()
        os.fstat(target)
        assert not owner.closed and owner.cleanup_failed
    finally:original(target)


@pytest.mark.parametrize('change',['mode','inode','late_extra'])
def test_output_inventory_is_pinned_across_open_and_read(layout,monkeypatch,change):
    from modellab.downloads.safefs import Folder
    root,manifest=layout
    with api().PreparationFiles(root,'prepare-train',manifest['operation_id'],lambda:None) as owner:
        output=root/'output'/'preparation.json';output.write_bytes(b'[]');output.chmod(0o400)
        original=Folder.open
        def replace(self,name,mode,**kwargs):
            if name=='preparation.json':
                if change=='mode':output.chmod(0o600)
                elif change=='inode':
                    output.unlink();output.write_bytes(b'[]');output.chmod(0o400)
                else:
                    extra=root/'output'/'close.json';extra.write_bytes(b'x'*(8*1024*1024));extra.chmod(0o400)
            return original(self,name,mode,**kwargs)
        monkeypatch.setattr(Folder,'open',replace)
        with pytest.raises((OSError,ValueError)):owner.read_output('preparation.json',1024)


def test_final_authority_callback_cannot_replace_already_checked_output(layout,monkeypatch):
    root,manifest=layout
    with api().PreparationFiles(root,'prepare-train',manifest['operation_id'],lambda:None) as owner:
        output=root/'output'/'preparation.json';output.write_bytes(b'[]');output.chmod(0o400)
        original=owner._output_inventory;inspected=0
        def inventory():
            nonlocal inspected
            result=original();inspected+=1;return result
        monkeypatch.setattr(owner,'_output_inventory',inventory)
        def authority():
            if inspected==2:
                output.chmod(0o600);output.write_bytes(b'{}');output.chmod(0o400)
        owner.check_stop=authority
        with pytest.raises((ValueError,OSError)):owner.read_output('preparation.json',1024)
