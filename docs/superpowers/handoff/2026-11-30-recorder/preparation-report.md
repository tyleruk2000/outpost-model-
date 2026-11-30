# Outpost image preparation, 30 November 2026

The lab prepared `modellab-recorder-outpost:2ff2e7f` for Linux ARM64.
Docker reported image ID `sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe`.
Use that ID to start this build.

The build context came from a Git archive of Outpost revision
`2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. Its SHA-256 was
`32a18aaf9921766f50bcfd93487ce1a4461d1a3b07e06291ebe2afecf27ae621`.
The embedded Git commit ID matched, and the extracted Dockerfile matched the
Git blob byte for byte. Inspection confirmed both the revision and archive
digest in the finished image labels.

Docker's credential helper stalled during public registry resolution. An
anonymous configuration under the private temporary directory resolved the
frontend. This version of BuildKit failed to reread the archive from standard
input, so the successful build ran against its extracted contents. Outpost's
original build fetched its dependencies, map assets and bundled semantic
search model. It packaged 3,845 files. Real chat acceptance still needs a
locally available Linux Ollama image and local Ollama model weights.

After the build, the sibling checkout's HEAD, status and full staged and
unstaged patches matched the recorded baseline, including its owner's staged
Beads change. All prior Docker image tags retained their IDs. Docker listed
zero running containers before and after preparation.

The archive, build logs, inspected labels, image lists, container lists and
post-build checkout observations are in
`/private/tmp/modellab-recorder-prepare-bgfJU7g6/` on the preparation machine.
The successful log is `build-from-archive.log`. The source baseline is in
`/private/tmp/modellab-recorder-baseline-3by7swmf/`.
