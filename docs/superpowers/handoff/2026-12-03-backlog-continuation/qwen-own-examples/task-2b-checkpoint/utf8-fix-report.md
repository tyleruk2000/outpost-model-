# Component 2 UTF-8 review fix

Reviewer finding confirmed: json.loads(bytes) auto-detected UTF-16/32. Reproduced reviewer2RED+3GREEN and checked-in regression2RED+12GREEN before the fix. checkpoint._json now explicitly decodes byte headers as strict UTF-8 before JSON parsing; errors remain fixed private-safe ValueError with suppressed decoding context. String-valued manifest parsing remains strict existing JSON handling.

Final focused command used the prior six pure test files plus /private/tmp/test_qwen_task2b_c2_review.py with PYTHONPATH=/private/tmp/qwen-own-task2b/examples/standard_tools:/private/tmp/qwen-own-task2b/examples/standard_tools/tests and root server .venv/bin/python -m pytest. Result62passed in0.15s (57checked-in+5reviewer). Logs /private/tmp/qwen-task2b-c2-utf8-red.log and qwen-task2b-c2-utf8-owned-red.log retain RED evidence.

Only checkpoint.py and its test changed. Original component1/component2 patches remain frozen. Corrected packages:
- /private/tmp/qwen-task2b-component2-utf8-fix.patch (fix only), SHA256 3c286a2b4bd6437765d8d35d37e58f6794f1500cb1f8b7872a57458285029054
- /private/tmp/qwen-task2b-component2-utf8-fixed.patch (component2), SHA256 b54deb3c8ff26cd5ad89c6320956a073754c35f5b2a057092038ea8db13801fe
- /private/tmp/qwen-task2b-components1-2-utf8-fixed.patch (components1+2), SHA256 45ebfa48309a1500e3fcc8eaa329b2a5bae97a013a114764528de4ea88c4af40
- /private/tmp/qwen-task2b-component2-utf8-fixed-hashes.json holds exact four component2file hashes.

No native code/model/process/source approval/root changes. Numerical checkpoint/backend paths remain unexecuted; all component2 report limitations still apply. Reviewer found no other confirmed issue; root adjudicates acceptance.
