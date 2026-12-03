# Teaching increment deployment

Source `c078e33966fdb5cdfb0f07c7f5caedbe1dba26af` was committed and pushed to
`origin/main`, then deployed using the existing guarded snapshot procedure.
The first push approval incorrectly reported missing publication permission;
root verified line 59 of the owner's attached request explicitly authorising
merge/push and the same push succeeded on review. No workaround was used.

Before restart, read-only local status showed zero tasks, no active/queued run,
all inspection counts zero, `busy=false`, and the recorder stopped. The guard
verified the running process/listener and source identity. The backup is
`/private/tmp/modellab-owner-rollback-20261203-091852`.

The restarted application is at `http://192.168.1.232:8321`, PID 48570. The home
deployment retains token-free viewing as authorised; separate coding-runner
protection and existing local model/runtime settings were retained. No live
Outpost source or service changes, new model downloads or owner training ran.

Read-only Chromium checked Map's new Models copy and its keyboard link to the
embedding inspector at 1440/390 in both themes. It checked the destination
heading as well as URL. All non-GET/HEAD requests, WebSockets and other origins
were blocked. Four checks passed with no violations/page errors or horizontal
overflow. Evidence: `/private/tmp/modellab-owner-app/continuation-live-check.json`.

After deployment and browser checks, root compared the complete owner-data
file inventory and SHA-256 values with the backup: **405 identical files,
zero additions and zero removals**. Logs:
`/private/tmp/modellab-continuation-teaching-deploy.log`.

This releases only the bounded teaching increment described in
[release evidence](teaching-release.md). Own-model fine-tuning, the Qwen lesson
product and active retention remain unfinished and independently tracked.
