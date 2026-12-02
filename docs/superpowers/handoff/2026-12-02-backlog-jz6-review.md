# Independent tokeniser fitting-input review

Reviewed the native fitting and verification providers for `lab-jz6`, including the catalogue receipt, version checks, linked and prepared data readers, and the timing of cancellation and publication. All 78 focused fitting-input, character, BPE and repository documentation tests passed on the reviewed state.

## Finding

The first receipt schema gave the version and algorithm version defaults and used `Literal[1]` under Pydantic's strict model mode. The installed runtime accepts omitted values, `True` and `1.0` as version 1. A partial or malformed receipt could therefore pass a check as current. Require both version fields to be present and exact integers with value 1. Preserve `legacy` for a missing receipt. The writer already supplies explicit version values. Sent to the implementation owner for a regression check.

## Verified behaviour

- The fit records the text used by the native fitter, using the complete prepared training split for character fitting, the code-point prefix for BPE, and the word prefix plus the single lookahead code point that decides whether the last piece finishes before the cut. Character fitting accumulates distinct characters and streams its digest. BPE still sends only its capped prefix to the native fit. Whole-word counts, tie ordering, end offsets and the piece-size policy come from the same splitter used by the fitter. Legacy text retains CR/LF characters, and the authored Unicode and same-dataset replacement tests check measured digests and native rule parity.
- The endpoint checks the requested native rule digest, opens the current catalogue through plain descriptors and checks both saved and current privacy before reading prepared text. File and metadata sizes are bounded. The text scan uses the existing bounded child slot and deadline, opens prepared files by descriptor, checks Parquet sizes before Arrow, and rechecks descriptor and filename versions. Linked originals still use their registered identities and relative plain-file reads. Disconnection or replacement returns unavailable rather than claiming a mismatch from unread evidence. The response carries status, scope and counts without text, physical paths or raw hashes.
- A cryptographic digest of the published rules binds the receipt to the ready catalogue record. The same lock serialises background Character/BPE cancellation against the ready-marker write. A cancellation that wins prevents a ready receipt and removes the staged rules. A successful ready write commits the receipt and its rule digest together. The authored cancellation tests exercise the publication boundary for both fitters. Reset removes the lab-managed record.
- A fitted-text comparison can succeed while its current document mapping has changed or is unavailable. Unsupported policies, malformed receipts, missed files and rule changes stay separate from proven text changes. The record describes the fitter's exact input and does not imply where a particular BPE operation happened historically. Descriptor checks describe stable observations at their reader boundaries. An independent filesystem edit after the last check is outside that observation.

## Rereview

The final receipt schema requires exact integer versions and prefix start, and a present split. The new HTTP regression covers missing and mistyped fields. Independently reran all 14 fitting-input tests against the correction and they passed. The original finding is resolved.

The final frontend review verified explicit mutations: catalogue refresh does
not repeat the check, and revision/consent changes reset and abort pending work.
Fifteen web and fourteen server checks passed. One copy issue was corrected:
scope now says "when fitted", since text appended beyond an originally exact
BPE cap is not part of the old fitting input. A verified prefix does not claim
the current expanded split was fitted in full.
