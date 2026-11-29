### Task 26: Storage and an archive location

**Files:** Create `server/modellab/storage.py`, `storage_routes.py`, `web/src/features/storage/*`; modify `settings.py`, `training/runs.py`, `kinds/registry.py`, navigation; tests `test_storage.py`, web tests.

**Interfaces — produces:**
- `GET /api/storage` → `{"data_dir", "free_bytes", "total_bytes", "items": [{"type": "run" | "dataset" | "tokeniser" | "upload", "id", "name", "bytes", "archived": bool}], "archive": {"path", "connected": bool, "free_bytes"} | null}`.
- `PUT /api/settings {"archive_dir": str | null}`: the folder must exist, be writable, not be inside the data folder nor contain it; the lab writes `.modellab-archive.json` `{"id"}` at its root and records the id; at start-up and on each use the marker is checked (a different or missing marker → `connected: false`).
- `POST /api/runs/{id}/archive` and `/restore`: background tasks with `storage.progress` events that copy `checkpoints/` and `snapshots/` to `<archive>/runs/<id>/`, verify sizes, then remove the source (copy, verify, then delete; never a bare move across disks). `RunInfo` gains `archived: bool`. Refused for the active or a queued run.
- `load_adapter` reads an archived run's checkpoint from the archive; archive not connected → `LabError("archive_not_connected", …)`. Continue and One step on an archived run say to restore it first. Deleting an archived run removes its archive folder too, only when connected (else refused).
- Web **Storage** page: usage by item with delete, free space, the archive setting with its explanation (why training stays local), archive/restore per run with progress, and the marked state in the runs list.

- [ ] **Step 1: Failing tests:** archive then explore from the archive works; restore brings the files back byte for byte; an interrupted archive (kill between copy and delete) leaves a usable run and is completed or cleaned at the next start; a folder without the lab's marker at the configured path is `connected: false` and nothing is read from it; the archive folder inside the data folder is refused; archiving the active run is refused; usage totals match the folders.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check. Commit.

