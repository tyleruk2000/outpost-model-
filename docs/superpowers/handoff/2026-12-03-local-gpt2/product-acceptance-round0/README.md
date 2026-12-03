# First actual guarded attempt: refused before model admission

Source26b9b4359ddecb28d0591ba005d49ca443927e917642b4788db8a5d3f963f45a, commit6dfb566. Runner started a fresh isolated lab, built authored documents and scanned the development source. The first native admission child failed reading its launch manifest: checked_file requested O_RDONLY on protected /private/var/folders during its no-follow ancestor walk. The existing guard correctly denied that directory read. No model preparation/training/full-size scenario completed.

Native child exited1 with confirmed exit, no stage observations and sampled peakRSS29,605,888bytes. Server PID37190 exited0. Original fixture inventories and the frozen source snapshot remained identical before/after. Workspace /private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-gpt2-acceptance-y4v57rjr is retained. Raw failure evidence is adjacent; it is not successful acceptance.

Root harmless Seatbelt probe reproduced O_RDONLY ancestor refusal. Darwin O_SEARCH traversed to the explicitly allowed leaf, while directory listing on that handle failed and unrelated file content remained denied. Narrow checked_file traversal fix is in independent implementation/review; profile/policy expansion is not proposed. Script /private/tmp/probe-gpt2-directory-search.py and disposable probe /private/tmp/gpt2-directory-search-p5lye4mh.
