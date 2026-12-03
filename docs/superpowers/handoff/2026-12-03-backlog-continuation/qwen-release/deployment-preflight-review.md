# Qwen deployment preflight review

Read-only source comparison against the previously used snapshot helper and wrapper. No script execution, native probes, owner requests, process signals, backups or deployment occurred during this review.

**One narrow P2 timing finding:** the new relocated CPU/MPS checks run after the existing idle/task/recorder and exact PID/cwd/listener checks, but before the owner process is signalled. These probes add a potentially long stage (up to 600 seconds per helper); the old readiness and process identity observations may therefore be stale when `os.kill` runs. Owner work can begin, or process/listener identity can change, during this new stage. Re-run the existing readiness and exact process checks immediately after successful probes and immediately before signalling. Also compare the complete current owner-file fingerprint inventory with the verified backup at that barrier, refusing a changed data set rather than proceeding with an outdated backup. This is a small placement/recheck correction for the new phase, not a redesign of the old deployment mechanism.

The remaining new behaviour is consistent with the intended scope:

- The wrapper still creates/verifies the backup before invoking deployment. The added operator source path names the already approved public local Qwen bundle; it does not trigger acquisition or owner training.
- The snapshot remains a git archive of the selected current committed HEAD, checked against the tested source tree before it is used. The new symlink is added only inside that copied snapshot and points to the already installed optional environment. There is no install/update command or guard/source-lock alteration.
- `PYTHONPATH` points to the copied snapshot's server; `cwd` is the snapshot. Module `ROOT` consequently resolves to the snapshot, while the training runtime's resolved virtualenv path stays the provisioned environment. The existing native read fence admits the resolved virtualenv and interpreter paths, so the symlink arrangement is structurally compatible. Actual relocation feasibility is still established only when the proposed explicit lightweight checks execute successfully.
- Probe input is the disposable Gate 2 asset receipt, and outputs are under a newly created private probe directory. The helper uses metadata/dependency checks and a small FP32 device calculation; it does not open model weights, train, infer replies or download files. Its subprocess uses the existing minimal runtime environment and source-locked guard.
- Failure before the owner's stop leaves the running app untouched. The existing rollback path, home viewing-token setting, coding-runner protection and Spark/MiniLM/Ollama environment values are unchanged by the diff.

Acceptance pending the final post-probe readiness/identity/backup barrier. Full gates, final commit, actual preflight execution, owner stop/restart and post-deployment preservation checks remain root responsibilities.

Reviewed candidate hashes:
- `/private/tmp/modellab-deploy-qwen-snapshot.py`: `5098911b4dbbf5340f74953ae35af4c2650ac70ec2bd25671c4389d6153292d7`
- `/private/tmp/modellab-deploy-qwen.py`: `8ff0454ea5e2e46115f147c3f151cba26b8b052136221b9110373c949ef380c0`

## Fix round 1: accepted

The new post-probe barrier closes the finding. After the relocated checks finish, it rebuilds the complete current owner-file SHA256 inventory and requires equality with the verified backup, requires the process metadata to remain equal to the earlier record, and then repeats the existing activity/task/recorder and PID/cwd/listener checks immediately before the signal. Changed data, metadata or activity therefore refuses before stopping the owner app. The original source/snapshot/runtime checks and rollback behaviour are retained.

Read the isolated four-scenario barrier test: it extracts the actual final barrier and substitutes temporary files, a fake identity checker and a fake signal function; valid state reaches the fake signal, while changed data, changed metadata and busy state do not. Root reports all four passing. I parsed the final helper successfully and reviewed those scenarios; I did not execute deployment or any owner-facing action.

Final snapshot-helper SHA256: `4ca703aaadda65829571d37d1e2f854d65ebea32d477e0e0120f6bbe6fdbd199`.

Narrow deployment-prep changes accepted. Actual runtime preflight, final source/gates, backup, restart and preservation results remain execution-time responsibilities; this review is not evidence that deployment has happened.
