# Joined source verification — accepted

Read-only root audit after constructor/streaming commit2e2a290 plus the reviewed auxiliary import seam. Canonical source revision **22d8558cae230dc5d9c5125a6f43d22841dbb8cfdd22ae49f252d5e599f385ca**.

Verified the exact manifest equals accepted streaming source d868648d… with only the accepted auxiliary.py hash substituted. All39 actual file SHA-256 values match; the supervisor's AST-extracted SOURCE_FILES has exactly39 unique members and exactly matches the manifest. Every accepted constructor component/collector and streaming file matches its frozen after hash (manifest intentionally unioned, guard intentionally superseded by streaming). Both auxiliary source and its two-test addition match their accepted hashes.

Held-source runtime.py and publication.py match committed22e8807 bytes. Comparison matches the accepted constructor snapshot over22e8807, retaining the held-source polling code plus runtime_authority. Policy bytes match the accepted pre-constructor baseline exactly. No dependency was dropped.

All four admission/preparation/training/comparison construct_owned sites pass the exact checked runtime authority. Final supervisor launch sequence is full checked_sources equality, check_stop, irreversible mark_launch_attempted, then direct Popen; no intermediate staging/publication step moved after the checks.

Actual normal-entry checked_sources() executed read-only with bytecode writes disabled and returned the exact combined revision. No model, app, native child, broad test suite or root edit was performed. This accepts source composition only; root's pending focused gate and fresh actual round5 remain separate evidence.
