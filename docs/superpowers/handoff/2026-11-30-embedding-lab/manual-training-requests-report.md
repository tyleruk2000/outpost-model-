# Controller verification of manual training requests

The literal Python programme and all five shell blocks from
`docs/manual-training-requests.md` were extracted unchanged and executed on a
fresh practice lab with matching frozen server code from `5754684`. The client
used dead inherited proxies; each curl used its documented direct loopback
option. The prepared sample came from the corrected lifecycle command.

Practice root: `/private/tmp/Model lab manual requests upf6ke0j`. Ordinary run `4cccae18d424`.
Experiment `2bf1a9b8c5b8`; its runs `3dbbd774245c` and `5049aae064e4`.

The estimate reported 107,840 parameters. All three requests settled at
Finished, update 24, with full checkpoints 12 and 24. The paired run configs
differed only in `use_mlp`: true versus false. Ordinary and baseline final
train/validation loss were 2.97643119096756 / 2.995197355747223; variant values
were 3.007468354701996 / 3.0290579557418824. These are fixture observations, not
values promised by the guide.

The browser followed the guide's exact before/after comparison actions for
run `54d481463459`, steps 0/24 and `Water`. Its complete returned comparison
equalled the terminal's saved JSON. Shared input pieces and next-piece chances
were visible. The ordinary run and paired experiment routes also opened, with
finished state and no browser errors. Request responses, final settings and
measurements are saved at
`/private/tmp/modellab-manual-training-requests-evidence.json`. Browser script
and screenshot: `/private/tmp/modellab-manual-requests-browser.cjs`,
`/private/tmp/modellab-manual-browser-comparison.png`.

An earlier check attempted to open an agent-created fixture with older frozen
server code. Its dataset manifest already contained the concurrently added
Spark processor fields, so the older loader refused it before run creation.
Read-only inspection confirmed no extra run. The successful check above used
a new folder created by its own matching server version; no original fixture
was altered to make it load. A controller assertion then used the wrong key
`checkpoint_steps`; the actual API field is `checkpoints`. It was corrected
and the existing completed runs were verified through GET without resubmission.

The basic three-diagram guide rendered at 1,440 and 390 px in both themes,
without page overflow or browser errors. Final combined documentation and UI
verification follows the remaining manual-screen implementation.
