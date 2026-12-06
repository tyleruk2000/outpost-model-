# Fixed notes child for the learn-or-look-up lesson's Qwen arms

`source-hashes.json` names the child's code under `examples/standard_tools/chat_notes/`
and the three chat-tuning files it imports or reads (`chat_tuning/__init__.py`,
`chat_tuning/common.py` and `runtime/chat_tuning/policy.json`), each with its SHA-256.
`tuning/chat_process.py` (`checked_notes_sources`) refuses to start the child if any
file differs, if the list names a file anywhere else, or if one of the three is missing.

The child runs in the chat-tuning worker's fence (`NativeWorker(role='notes')`): no
network, writes only to the job's `output` and `cache` folders, exec only of the
interpreter, signals only to itself. It reads the job folder, its own code, the
chat-tuning code and policy, and the interpreter. It opens the verified float
Qwen3-0.6B snapshot copied into the job, answers questions greedily with thinking
off, and trains LoRA adapters on the notes' text with the base frozen. It writes no
files; adapters live only in the child and end with it.

This lock is separate from the chat-tuning worker's (`runtime/chat_tuning`), so the
chat-tuning lesson's measured numerical history stays bound to its own unchanged code.
