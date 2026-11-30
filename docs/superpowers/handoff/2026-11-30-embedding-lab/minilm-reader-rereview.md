# MiniLM reader correction review

**Verdict: approved for the isolated reader.** The precision finding and
streaming correction are resolved. The JavaScript control count is accurate.

The original and corrected sets of nine SHA-256 values match their snapshots.
The workspace matches the corrected set. The supplied patch SHA-256 was
`f079cc3bf17ce7ce96d1d9c64b519cfbb3ee2cf7b70dc922cc7be104ed326b00`.
The four changed paths are `README.md`, `minilm.py`, `reader.py`, and
`tests/test_reader.py` in the optional reader project. The updated real-model
receipt matches its recorded SHA-256.

- **FP32.** `reader.py:274` disables CPU autocast across the actual BERT
  forward and masked mean, while retaining autograd and restoring the
  caller's autocast setting. The regression suite checks the real FP32
  gradient and a real update to a selected encoder bias. My pinned-model
  repeat confirmed bit-identical vectors, per-stretch means and complete
  selected trace values with and without ambient BF16 autocast for a
  single stretch and a three-stretch input.
- **Stdin.** `minilm.py:31` decodes in bounded UTF-8 reads, checks decoder
  completion even past the retained prefix, and tracks omitted UTF-16
  units through EOF. Independent probes compared the exact decoded prefix
  and omitted count against the in-memory function for 21 combinations of
  length and byte chunk size, including mixed BMP and supplementary text.
  A synthetic 32 MiB stream requested no reads over 65,536 bytes and used
  493,925 bytes of peak traced Python allocations inside the helper. It
  retained 50,000 UTF-16 units and counted all omitted units. The CLI
  tests exercise split code points and malformed and incomplete UTF-8
  after the prefix.
- **Reference parity.** The evidence now says 20 of 22 controls matched,
  with Greek final sigma and supplementary CJK still explicitly different.
  The 30,522-entry vocabulary check and the policy distinction are unchanged.

The focused suite passed **47 tests in 2.56 s** independently, with the actual
pinned model and verified JavaScript reference. The managed process denied
the outbound connection control with EPERM and the newly created HF cache
remained empty. The independent run used the previously verified disposable
import. The implementer's explicit macOS network-denial run also passed all
47 with a fresh import. No core suite was run for this scoped rereview and no
product files were edited.

Independent disposable review root:
`/private/tmp/modellab-minilm-reader-rereview.dd6tAJte`.
