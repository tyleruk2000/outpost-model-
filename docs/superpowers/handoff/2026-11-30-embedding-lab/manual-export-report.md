# Manual dataset ZIP export verification

The guide's complete Python block and both shell fences were extracted unchanged
and executed in the disposable frozen core candidate
`/private/tmp/modellab-manual2-guide-hzvvuc59` against practice folder
`/private/tmp/Model lab manual requests upf6ke0j`, server PID 86921 on port 18321.
The system response matched the canonical folder with network false before
any export. The practice server was stopped cleanly afterwards.

Both shell blocks returned zero. Actual dataset ae3f8947779e produced an
eight-member, 35,490-byte ZIP. Its training text had 17,802 code points and
SHA-256 71b47e5c3bff46049291c8c65ea141d79f4b35b4a72708bb0a72245f323a5a6a.
Validation had 1,977 code points and SHA-256
df8220548596913c4c18e000677ba8f96168825ad472727bda08bbe7b86aeb86.
Both match the original lesson's input evidence. JSONL row keys were chars,
doc, doc_index, position, source and text. ZIP CRC validation returned no error.

The guide-produced ZIP digest was
5727bdb3fd85866e03955e8c457ebc9a0b2e05da565cf275bf132ba9b85fb4a8.
A second invocation refused the existing file before contacting the server;
the digest stayed unchanged. A separately requested earlier ZIP had different
archive timestamps, so whole-ZIP bytes are not claimed deterministic.

Exact commands, stdout and status are retained at
`/private/tmp/modellab-manual-export-evidence.json`. The code was saved as
`practice_export.py` only in the disposable candidate, as the guide directs.
No owner data, running owner app or Outpost service was involved.
Independent guide review and combined browser/gates remain pending.
