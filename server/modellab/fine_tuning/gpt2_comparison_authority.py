"""Operation-held immutable comparison identity with live permission checks."""
from contextlib import ExitStack
import os
from pathlib import Path
import stat
from .gpt2_assets import AssetService,HeldDirectory,SourceAccess,stamp,strict_json,digest


class CheckedComparisonAccess:
    """Pin selected metadata; never substitute a catalogue cache for authority."""
    def __init__(self,runs,run,asset,access,private,confirm_private,health):
        self.runs,self.run,self.asset,self.access=runs,run,asset,access
        self.assets=runs.assets;self.private=private;self.confirm=confirm_private;self.health=health
        self.root=Path(runs.data_dir);self.store_root=Path(runs.worker.store.root)
        self.config_path=Path(self.assets.config_file) if getattr(self.assets,'config_file',None) else None
        self.held=ExitStack();self.pins=[];self.closed=True;self.entered=False

    def _pin(self,path,limit):
        self.health()
        folder=self.held.enter_context(HeldDirectory(path.parent))
        fd=os.open(path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
        self.held.callback(os.close,fd)
        node=os.fstat(fd);before=stamp(node)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_size>limit:raise ValueError('Comparison metadata bound')
        raw=os.pread(fd,limit+1,0)
        if (len(raw)!=node.st_size or len(raw)>limit or stamp(os.fstat(fd))!=before
                or stamp(os.stat(path.name,dir_fd=folder.fd,follow_symlinks=False))!=before):
            raise ValueError('Comparison metadata changed while pinning')
        folder.recheck();self.pins.append((folder,path.name,fd,before))
        return raw

    def __enter__(self):
        if self.entered:raise ValueError('Comparison authority cannot be reused')
        self.entered=True
        try:
            if type(self.assets) is not AssetService or type(self.access) is not SourceAccess or self.config_path is None:
                raise ValueError('Concrete configured comparison access required')
            self.assets._authorise(self.access,self.confirm,'compare')
            self.source,self.permission,self.source_private,_=self.assets._current(self.asset.source_id)
            if self.access.source_id!=self.asset.source_id or self.access.action!='compare':raise ValueError('Comparison source differs')
            config=strict_json(self._pin(self.store_root/self.run.id/'config.json',262144))
            if config.get('id')!=self.run.id or config.get('kind')!='gpt2_lora' or digest(config.get('config'))!=digest(self.run.config):
                raise ValueError('Comparison run changed')
            original,manifest=self.assets._asset_metadata(self.asset.asset_id)
            raw=self._pin(self.root/'gpt2-assets'/self.asset.asset_id/'receipt.json',65536)
            if original!=self.asset or digest(strict_json(raw))!=digest(manifest):raise ValueError('Comparison asset changed')
            self._pin(self.config_path,65536)
            # Reconcile after capture too, closing every selection/capture race.
            self.assets._authorise(self.access,self.confirm,'compare')
            self.closed=False;self.check()
            return self.check
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def check(self):
        if self.closed:raise ValueError('Comparison access is closed')
        self.health()
        if (self.runs.assets is not self.assets or self.runs.data_dir!=self.root
                or self.assets.data_dir!=self.root or self.runs.worker.data_dir!=self.root
                or self.runs.worker.store.root!=self.store_root or Path(self.assets.config_file)!=self.config_path
                or self.access.authority is not self.assets._authority):raise ValueError('Comparison installation changed')
        self._check_pins()
        # Permission can be a live server callback; it is never memoised. The
        # operator file is pinned, so source removal/reconfiguration also fails.
        permission=self.assets.permission(self.asset.source_id)
        current_private=self.source.private or permission.effective_private or self.asset.source_id in self.assets._private
        if permission!=self.permission or not permission.authorised or current_private!=self.source_private:
            raise PermissionError('Current comparison permission changed')
        if self.private and not self.confirm:raise PermissionError('Private comparison acknowledgement required')
        self._check_pins();self.health()

    def _check_pins(self):
        for folder,name,fd,before in self.pins:
            folder.recheck()
            if stamp(os.fstat(fd))!=before or stamp(os.stat(name,dir_fd=folder.fd,follow_symlinks=False))!=before:
                raise ValueError('Comparison metadata changed')

    def __exit__(self,*_):
        self.closed=True;self.held.close()
