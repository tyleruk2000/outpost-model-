"""Run one export child with no network, few readable folders, bounded time and output.

The converter and the reference reader are third-party code from the pinned
llama.cpp checkout, so each runs as a child under macOS ``sandbox-exec`` with the
same fence as the lab's other native children (docs/architecture.md, "Guarded
native children"):

- no network;
- no file reads under /Users, /Volumes, /private/var/root, /private/var/folders and
  /private/tmp, except the job folder and the named folders;
- writes only to the job's ``output/`` and ``cache/`` folders and /dev/null;
- exec only of the named programs, and signals only to itself.

The child starts in a new session with a fixed environment. The parent checks the
clock and the size of ``output/`` every 0.1 s and kills the whole process group
when either limit is passed, and on every other way out, before it returns.

On a computer without sandbox-exec the child is refused unless the caller passes
``sandbox=False`` (the tests do on Linux); the guide says what that leaves open.
"""
import json
import os
import shutil
import signal
import subprocess
import time
import unicodedata
from pathlib import Path

SANDBOX = Path('/usr/bin/sandbox-exec')
PROTECTED = ('/Users', '/Volumes', '/private/var/root', '/private/var/folders', '/private/tmp')
POLL_SECONDS = 0.1
MAX_LOG_BYTES = 4 * 2**20


class Refused(RuntimeError):
    """The child passed a limit or failed; nothing it wrote is used."""


def _quote(path):
    """One path as a profile string: UTF-8 with only " and \\ escaped; control characters refused."""
    text = str(path)
    if any(unicodedata.category(ch) in ('Cc', 'Cs') for ch in text):
        raise ValueError('a sandbox path contains a control character')
    return json.dumps(text, ensure_ascii=False)


def executables(program):
    """A program, the file a link resolves to, and a framework Python's re-executed app binary."""
    found = {Path(program), Path(program).resolve()}
    app = Path(program).resolve().parent.parent / 'Resources/Python.app/Contents/MacOS/Python'
    if app.is_file():
        found.add(app)
    return sorted(found)


def profile(job, reads, programs):
    """The sandbox profile text for one job folder."""
    protected = ' '.join(f'(subpath {_quote(p)})' for p in PROTECTED)
    readable = ' '.join([f'(subpath {_quote(job)})', *(f'(subpath {_quote(p)})' for p in sorted(map(str, reads)))])
    runnable = ' '.join(f'(literal {_quote(p)})' for p in programs)
    return ('(version 1)\n(allow default)\n(deny network*)\n'
            f'(deny process-exec)\n(allow process-exec {runnable})\n'
            '(deny signal)\n(allow signal (target self))\n'
            f'(deny file-read-data {protected})\n(allow file-read-data {readable})\n'
            '(deny file-write*)\n'
            f'(allow file-write* (subpath {_quote(Path(job) / "output")}) '
            f'(subpath {_quote(Path(job) / "cache")}) (literal "/dev/null"))\n')


def environment(job):
    """No inherited variables; caches and temporary files stay in job/cache."""
    cache = str(Path(job) / 'cache')
    return {'PATH': '/usr/bin:/bin', 'HOME': cache, 'TMPDIR': cache, 'XDG_CACHE_HOME': cache,
            'HF_HOME': cache + '/hub', 'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
            'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONHASHSEED': '0',
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1'}


def folder_bytes(folder):
    """Total bytes of the regular files under one folder."""
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                pass
    return total


def _kill(process):
    """SIGKILL the child's whole group, then collect the child."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def run(job, command, *, reads, programs, seconds, max_output_bytes, stdin=None, sandbox=True,
        on_line=None):
    """Run command in job (which gets output/ and cache/), within the limits.

    Returns {'seconds', 'output_bytes', 'log'}. Raises Refused on a limit, a
    non-zero exit or a missing sandbox. With stdin given (bytes), on_line is called
    with each line the child prints and the reply lines are returned as 'lines'.
    """
    job = Path(job)
    for name in ('output', 'cache'):
        (job / name).mkdir(parents=True, exist_ok=True)
    if sandbox:
        if not SANDBOX.is_file():
            raise Refused('sandbox-exec is not on this computer, so the child would run unfenced')
        text = profile(job, reads, programs)
        (job / 'profile.sb').write_text(text)
        command = [str(SANDBOX), '-p', text, *map(str, command)]
    log_path = job / 'cache' / 'child.log'
    started = time.monotonic()
    with open(log_path, 'wb') as log:
        process = subprocess.Popen(command, cwd=job, env=environment(job), start_new_session=True,
                                   stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE if stdin is not None else log, stderr=log)
        try:
            lines = None
            if stdin is not None:
                lines = _exchange(process, stdin, started, seconds, job, max_output_bytes)
            while process.poll() is None:
                _limits(started, seconds, job, max_output_bytes, log_path)
                time.sleep(POLL_SECONDS)
            _limits(started, seconds, job, max_output_bytes, log_path)
            if process.returncode != 0:
                raise Refused(f'the child stopped with exit status {process.returncode}')
        finally:
            if process.returncode is None:
                _kill(process)
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
    return {'seconds': round(time.monotonic() - started, 2), 'output_bytes': folder_bytes(job / 'output'),
            'log': log_path.read_bytes()[-4096:].decode('utf-8', 'replace'), 'lines': lines}


def _limits(started, seconds, job, max_output_bytes, log_path):
    if time.monotonic() - started > seconds:
        raise Refused(f'the child ran longer than its {seconds} s limit')
    if folder_bytes(job / 'output') > max_output_bytes:
        raise Refused(f'the child wrote more than its {max_output_bytes:,} byte limit')
    if log_path.stat().st_size > MAX_LOG_BYTES:
        raise Refused('the child printed more than the log limit')


def _exchange(process, requests, started, seconds, job, max_output_bytes):
    """Send each request line and read exactly one reply line for it, within the limits."""
    import selectors
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    replies, buffer = [], b''

    def read_line():
        nonlocal buffer
        while b'\n' not in buffer:
            _limits(started, seconds, job, max_output_bytes, job / 'cache' / 'child.log')
            if not selector.select(POLL_SECONDS):
                if process.poll() is not None:
                    raise Refused(f'the child stopped with exit status {process.returncode}')
                continue
            chunk = os.read(process.stdout.fileno(), 1 << 20)
            if not chunk:
                raise Refused('the child closed its output early')
            buffer += chunk
            if len(buffer) > 16 * 2**20:
                raise Refused('the child printed a line longer than the limit')
        line, buffer = buffer.split(b'\n', 1)
        return line.decode('utf-8')

    replies.append(read_line())  # the start line
    for request in requests:
        process.stdin.write(request + b'\n')
        process.stdin.flush()
        replies.append(read_line())
    process.stdin.close()
    return replies


def fresh_job(parent, name):
    """A new empty job folder under parent."""
    job = Path(parent) / name
    if job.exists():
        shutil.rmtree(job)
    job.mkdir(parents=True)
    return job
