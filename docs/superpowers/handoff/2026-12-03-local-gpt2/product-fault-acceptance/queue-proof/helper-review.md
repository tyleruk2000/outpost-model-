# Queue proof v2 independent delta review

Accepted for the separately scheduled actual proof. Verified helper SHA256 f3f9c78129ab16824a8ac0681f90b37c7b4d8d5ec93a4158689f526d83f8e79b and inspected the full narrow fix.patch against the preserved failed helper. No product/source edits or changes to prior evidence.

The constructor target is now the actual gpt2_assets module imported locally by Gpt2Training._segment. Target lookup occurs before proof intent, environment mutation, worker construction or shared-state changes. The same counter is installed and restored at that exact module attribute. Existing queue/owned-preparation mutation, causal validator observer, predecessor-custody binding and cleanup logic are unchanged. A missing attribute still fails preflight (AttributeError); a noncallable attribute raises the explicit ValueError. Neither proceeds into work.

Fresh independent run: 19 pure/filesystem tests passed in 0.22 seconds, including both added boundary tests. The actual production _segment method executes its local imports and is deliberately stopped by its first recheck; frame inspection confirms its constructor local is the installed sentinel, and no constructor call occurs. This is stronger than a mocked module fixture but does not exercise queue scheduling, model allocation or native custody. The old started intent remains a failed preflight, and actual v2 acceptance awaits root's separate serial-lane execution and evidence review.

Command: PYTHONPATH=server server/.venv/bin/python -m pytest --noconftest -o addopts='' /private/tmp/gpt2-queue-proof-v2/test_constructor_boundary.py /private/tmp/gpt2-queue-proof-v2/test_remaining_proof.py -q. No Popen/server/browser/model/native/guard work or owner-data access performed.
