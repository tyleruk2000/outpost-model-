# Task 31 independent review findings

## lab-hny.32.1: Create unique private Docker backups and verify success

Important: docs/docker.md backup redirects to fixed modellab-data.tar.gz under host umask (022 yields0644), exposing archived0600access-token/private data and overwriting an earlier backup. Use unique owner-only mktemp archive or private noclobber destination, fail clearly on backup failure, verify success; test permissions and previous backup preservation.

## lab-hny.32.2: Exclude Beads credential key from Docker context

Minor: .dockerignore misses .beads-credential-key named in .gitignore. Exclude **/.beads-credential-key and test. Keep credentials out of transferred build context.

## lab-hny.32.3: Include known guide source files in Docker build stage

Minor: report claims all known Task28Guidebuildinputs, but Dockerfile omits compose.yaml linked by docker.md and server/tests/test_kinds.py plus test_examples.py linked by adding-a-model-kind and attention-in-numpy. Include selective known sourcefiles inwebbuildstage or narrowclaimandcarry explicitfollowup; prefercompleteknowninputsnow.

Independent fix round 1 approved all three findings. The reviewer verified the
recorded actual backup, rebuilt source assets and Docker context export. No new
breakage in the fix delta. Full repository gates follow.
