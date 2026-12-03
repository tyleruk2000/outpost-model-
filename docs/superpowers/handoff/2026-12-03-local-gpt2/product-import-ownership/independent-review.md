# Shared import lease seam — independent acceptance

Accepted patch `a39b1f8f4dfb1992cffbf08252737b2e2a5e204a7e6f06178011fa2301bf5465`. Verified exact patch and both candidate file hashes. Two production lines add import as a recognised non-heavy kind; existing native-kind mapping, concrete lease ownership, teardown confirmation and verifier remain unchanged.

Import reservations are held in the existing reset/shutdown-visible auxiliary lifetime registry. They leave the heavy slot free, retain strong writer references until settlement, and are revoked by shutdown without being silently released. `verifies_auxiliary_lease` explicitly rejects every non-heavy lease, so an import lease cannot authorise product model work, including while a separate genuine heavy lease is active. The seam creates no native pending-custody ticket, route or app registration.

Independent run: **22 passed in0.68s**, including the supplied20 auxiliary tests and two additional probes in `/private/tmp/test_qwen_import_aux_review.py`: real-app reset returns409 while import is held; import never passes native verification while concurrent heavy progress remains available. No model/native jobs, root edits or outward calls. No findings.

Acceptance is limited to this shared seam. The private own-example importer/service remains outside this review. Root must merge against current shared sources and refresh the GPT-2 source manifest before fresh execution proof; this package's old source inventory is not a new proof identity.
