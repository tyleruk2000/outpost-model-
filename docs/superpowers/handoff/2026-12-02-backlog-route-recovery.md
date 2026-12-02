# Nested page recovery — lab-sf8.2.1

The real beginner audit confirmed no main heading at malformed nested Datasets,
Tokenisers and Runs addresses. Reused the existing NotFound view with an optional
destination and label. Each nested router now has a fallback to its own list;
existing index, comparison, ID, one-step and timeline routes retain precedence.

Three regression cases first failed for absent recovery. A later harness-only
EventSource error was corrected with the existing passive event hook mocked;
all three cases then passed, including keyboard focus and destination checks.
Real Chromium navigated each malformed address and returned by keyboard. The
combined audit/Knowledge browser run passed all four cases in19.7 seconds.
Only disposable authored data was used and the server shut down.

Independent read-only review by rag_polish approved router precedence, preserved
global fallback behaviour and absence of a mutation side effect. No findings.
This change does not handle lazy module failures or rewrite valid deep links.
