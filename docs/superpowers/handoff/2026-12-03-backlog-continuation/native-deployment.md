# Native fine-tuning deployed on the Mac

Release `4e0cc611cf9abf3cf68cea1b1b2cc9a141cc174d` is pushed to main and
running at <http://192.168.1.232:8321>. Open **Train → Fine-tune a saved model**
or <http://192.168.1.232:8321/train/fine-tune>.

- Source snapshot: `/private/tmp/modellab-owner-preview/4e0cc611cf9a`.
- Process: 63089, recorded in `/private/tmp/modellab-owner-app/process.json`.
- Backup: `/private/tmp/modellab-owner-rollback-20261203-100724`.
- Before restart the guarded deployment checked no active tasks/training/queue,
  idle inspection state and stopped recorder, then checked the expected owned
  listener/process identity. It paired the tested build with exact committed
  source bytes.
- All **405 owner data files** matched the backup's SHA-256 values after restart
  and again after live browser checks. The complete inventory also matched:
  **no added, removed or changed files**.
- Home viewing token remains disabled as authorised. Separate coding-runner
  protection and existing optional-runtime settings remain configured.
- Read-only live Chromium checked native entry and Guide at 1440/390 in both
  themes: four checks passed, no page errors, no horizontal overflow, no blocked
  mutation/external/WebSocket requests. Preview remained disabled on passive
  entry; no owner model was opened or trained by this verification.

Logs: `/private/tmp/modellab-native-owner-deploy.log` and
`/private/tmp/modellab-owner-app/native-live-check.json`. Root's exact inventory
comparison returned 405 files with equality. Product/gate evidence is in
`native-release.md`; this is the deployment receipt.

Native own-model Task `lab-036.8` meets its acceptance. Local GPT-2, authored
Qwen runtime/UI, custom Qwen rows, exports and remaining teaching/retention
programme are not complete. Fixed contracts alone do not advertise execution.
