# Round 2 — development training passed, restart proof refused

Source `74639af3dfab0cdcd41a58f2025ee68ed0a869f853bf0ae9db2725a6520d6e18` passed actual development admission and preparation. Run `3bf40cbe96c7` finished three updates; run `94bc7a48942f` stopped at update one. The server exited zero before the intended fresh-server Continue. The proof sampler immediately observed a sampled process still alive and refused restart. No Continue, standard-size scenario or complete acceptance is claimed.

A later independent exact-PID/creation-time read found all 14 sampled identities gone. This does not retrospectively establish immediate settlement or identify the lingering process. The last sample contained the server and a child created near startup. A bounded proof-only wait is being investigated; it must still refuse if any exact sampled identity remains live. No process was signalled to make this check pass.

Original fixture and execution-source before/after inventories match. Full disposable evidence remains in `/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-gpt2-acceptance-axrlwnd5/evidence`. Owner deployment and data unchanged.
