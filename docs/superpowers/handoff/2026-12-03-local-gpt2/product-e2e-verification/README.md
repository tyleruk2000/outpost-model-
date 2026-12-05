# Final browser release gate

The complete fresh disposable browser suite passed **97 tests**, with 10 optional
tests skipped, in 7.3 minutes. Server76966 shut down cleanly. The separate actual
GPT-2 acceptance browser flow is archived in `../product-browser-acceptance/`.

The first gate found a stale chart assertion and reset failures. The chart's
Home key selects starting step zero, where no loss was measured; the test now
checks that state, then the measured first update with ArrowRight, and step40
with End, both live and after reload.

Reset-response diagnostics identified the cause of the remaining failures:
authored offline Recorder fixtures left unpaired captures in shared disposable
test data. Reset correctly retained evidence because it could not exclude an
unknown writer. Both fixtures now use unique session IDs and finally remove
only their completed subprocess-owned capture after checking the disposable
root, canonical parent and exact directory identity. Unknown replacements are
preserved. No runtime pairing was invented and no product guard was changed.

The implementer report and root's independent diff review cover both fixtures.
The real five-test Recorder → reset → chart → reset → Recorder sequence passed
in 19.3 seconds before the final full gate. Earlier failed logs remain archived;
they have not been relabelled as successes. All runs used isolated temporary
data, disabled optional retention enrolment and no owner-data cleanup.
