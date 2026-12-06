"""Own-Qwen sandbox profile: path quoting (fix check A).

``json.dumps`` writes non-ASCII as ``\\uXXXX``, which the sandbox profile
language does not decode, so a rule for a path such as ``.../café`` silently
matched nothing. The profile now writes each path as UTF-8 and refuses NUL and
control characters before anything launches. The real ``sandbox-exec`` test
checks the escaping relied on (double quote and backslash escaped, everything
else literal) on this Mac. Nothing is downloaded and no model is opened.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from prerequisites import SANDBOX_EXEC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
from qwen_examples import supervision  # noqa: E402

needs_sandbox_exec = pytest.mark.skipif(
    sys.platform != 'darwin' or not SANDBOX_EXEC.is_file(),
    reason='needs macOS /usr/bin/sandbox-exec to apply a real profile')

AWKWARD = 'café "q\\ (x)'


def profile_for(job, *, sources=(), directories=(), runtime_roots=(), executables=()):
    return supervision.seatbelt_profile(Path(job), [Path(p) for p in sources], [Path(p) for p in directories],
                                        [Path(p) for p in runtime_roots], [Path(p) for p in executables])


def test_non_ascii_paths_are_written_as_utf8_not_escapes():
    job = Path('/private/tmp') / AWKWARD / 'job'
    profile = profile_for(job, sources=[job.parent / 'é.py'], executables=['/usr/bin/touch'])
    assert '\\u' not in profile
    assert '(subpath "/private/tmp/café \\"q\\\\ (x)/job/output")' in profile
    assert '(literal "/private/tmp/café \\"q\\\\ (x)/é.py")' in profile


@pytest.mark.parametrize('bad', ['\x00', '\n', '\r', '\t', '\x1b', '\x7f', '\x85', '\udcff'])
@pytest.mark.parametrize('where', ['job', 'sources', 'directories', 'runtime_roots', 'executables'])
def test_control_characters_in_any_profile_path_are_refused(bad, where):
    good = Path('/private/tmp/ok')
    arguments = dict(job=good, sources=[good / 'a.py'], directories=[good], runtime_roots=[good],
                     executables=['/usr/bin/touch'])
    value = good / ('x' + bad + 'y')
    arguments[where] = value if where == 'job' else [value]
    with pytest.raises(ValueError, match='control character'):
        profile_for(**arguments)


def run(profile, *argv):
    return subprocess.run([str(SANDBOX_EXEC), '-p', profile, *map(str, argv)], capture_output=True, timeout=30)


@needs_sandbox_exec
def test_real_sandbox_allows_and_refuses_inside_an_awkward_path(tmp_path):
    base = Path(os.path.realpath(tmp_path)) / AWKWARD
    job = base / 'job'
    for folder in (job / 'output', job / 'cache'):
        folder.mkdir(parents=True)
    source = base / 'é source.py'
    source.write_text('pinned\n')
    outside = base / 'outside.txt'
    outside.write_text('private\n')
    profile = profile_for(job, sources=[source], directories=[base],
                          executables=['/usr/bin/touch', '/bin/cat'])
    # Allowed: a write inside job/output, and reading the named source.
    assert run(profile, '/usr/bin/touch', job / 'output' / 'written').returncode == 0
    assert (job / 'output' / 'written').is_file()
    read = run(profile, '/bin/cat', source)
    assert read.returncode == 0 and read.stdout == b'pinned\n'
    # Refused: a write in job/ itself, and reading an unnamed file under a
    # protected root in the same awkward folder.
    assert run(profile, '/usr/bin/touch', job / 'denied').returncode != 0
    assert not (job / 'denied').exists()
    refused = run(profile, '/bin/cat', outside)
    assert refused.returncode != 0 and refused.stdout == b''
