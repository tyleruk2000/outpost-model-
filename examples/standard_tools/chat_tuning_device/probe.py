"""Fixed tiny FP32 device check. No model, optimiser, generation or network."""
import errno
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import threading

MAX_FRAME=262144
ROOT=Path(__file__).resolve().parents[3]

def denied(call):
    try:call()
    except OSError as error:
        if error.errno in (errno.EACCES,errno.EPERM):return error.errno
        raise
    raise ValueError('native boundary permitted forbidden access')

class DeviceMemory:
    """O(1) native allocation telemetry, watched until the helper closes."""
    def __init__(self,torch,active):
        self.torch=torch;self.active=active;self.stop=threading.Event();self.lock=threading.Lock()
        self.count=0;self.peak=0;self.last=None;self.thread=None
        if active:
            self.read()
            self.thread=threading.Thread(target=self.poll,daemon=True);self.thread.start()
    def read(self):
        if not self.active:return
        driver=self.torch.mps.driver_allocated_memory()
        active=self.torch.mps.current_allocated_memory()
        recommended=self.torch.mps.recommended_max_memory()
        if driver>12*2**30:raise ValueError('native MPS driver limit')
        with self.lock:
            self.count+=1;self.peak=max(self.peak,driver)
            self.last=dict(driver_bytes=driver,active_bytes=active,recommended_bytes=recommended,
                           sample_count=self.count,peak_driver_bytes=self.peak)
    def poll(self):
        try:
            while not self.stop.wait(.125):self.read()
        except BaseException:os._exit(73)
    def snapshot(self):
        with self.lock:return dict(self.last) if self.last else None
    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():raise RuntimeError('native telemetry thread did not stop')
        return self.snapshot()


def observe(job,device):
    runtime=json.loads((ROOT/'runtime/chat_tuning/policy.json').read_bytes())['runtime']
    actual={name:importlib.metadata.version(name) for name in runtime if name!='python'}
    actual['python']=f'{sys.version_info.major}.{sys.version_info.minor}'
    if actual!=runtime:raise ValueError('optional runtime mismatch')
    system=platform.system();machine=platform.machine();macos=platform.mac_ver()[0]
    hardware=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],text=True,timeout=2).strip()
    if (system,machine,macos,hardware)!=('Darwin','arm64','15.6.1','Apple M2 Max'):
        raise ValueError('unmeasured platform')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':raise ValueError('fallback must be disabled')
    if set(os.environ)&{'HOME','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','SSH_AUTH_SOCK','AWS_PROFILE','HTTPS_PROXY','HTTP_PROXY'}:
        raise ValueError('ambient credentials or proxy environment')
    sentinel=job.parent/'outside-sentinel'
    with socket.socket() as connection:
        network=denied(lambda:connection.connect(('127.0.0.1',9)))
    read=denied(sentinel.read_bytes);write=denied(lambda:sentinel.write_bytes(b'forbidden'))
    # Native arithmetic only, on the requested device. Tensor sizes are fixed.
    import torch
    if device=='mps' and not torch.backends.mps.is_available():raise ValueError('native MPS unavailable')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    memory=DeviceMemory(torch,device=='mps')
    with torch.inference_mode():
        matrix=torch.tensor([[1.,2.],[3.,4.]],dtype=torch.float32,device=device)
        vector=torch.tensor([2.,-1.],dtype=torch.float32,device=device)
        product=torch.mv(matrix,vector)
        result=product.square().sum()
        if device=='mps':torch.mps.synchronize()
        if any((tensor.device.type,tensor.dtype)!=(device,torch.float32) for tensor in (matrix,vector,product,result)):
            raise ValueError('actual tensor placement differs')
        value=result.item()
    if not math.isfinite(value) or value!=4.0:raise ValueError('native arithmetic failed')
    memory.read()
    return dict(mps=memory.snapshot(),device=result.device.type,dtype=str(result.dtype).removeprefix('torch.'),result=value,
        runtime=actual,system=system,machine=machine,macos_version=macos,hardware=hardware,
        network_errno=network,outside_read_errno=read,outside_write_errno=write,
        model_opened=False,training_performed=False,inference_available=False),memory

def main():
    if len(sys.argv)!=3 or sys.argv[2] not in ('cpu','mps'):raise ValueError('fixed selected device required')
    job=Path(sys.argv[1]);device=sys.argv[2]
    for sequence,command in ((1,'probe'),(2,'close')):
        raw=sys.stdin.buffer.readline(MAX_FRAME+1)
        if not 0<len(raw)<=MAX_FRAME:raise ValueError('request bound')
        request=json.loads(raw)
        if request!={'version':1,'sequence':sequence,'command':command,'payload':{}}:
            raise ValueError('fixed probe protocol')
        if command=='probe':payload,memory=observe(job,device)
        else:payload={'mps':memory.close()}
        reply=json.dumps(dict(version=1,sequence=sequence,command=command,payload=payload),allow_nan=False).encode()+b'\n'
        if len(reply)>MAX_FRAME:raise ValueError('reply bound')
        sys.stdout.buffer.write(reply);sys.stdout.buffer.flush()

if __name__=='__main__':main()
