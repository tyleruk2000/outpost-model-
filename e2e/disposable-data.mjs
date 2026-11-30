import { lstatSync, mkdtempSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

function directoryIdentity(path) {
  const stat = lstatSync(path, { bigint: true });
  if (!stat.isDirectory() || (stat.mode & 0o077n) !== 0n) {
    throw new Error("The Playwright data folder must be a private directory.");
  }
  return `${stat.dev}:${stat.ino}`;
}

/** Check the canonical path and the directory created by this runner. */
export function assertDisposableDataDir(path) {
  const runner = process.env.MODELLAB_E2E_RUNNER_PID;
  if ((runner !== String(process.pid) && runner !== String(process.ppid)) ||
      typeof path !== "string" || path !== process.env.MODELLAB_E2E_DATA ||
      dirname(path) !== realpathSync(tmpdir()) || !basename(path).startsWith("modellab-e2e-") ||
      path !== realpathSync(path) || directoryIdentity(path) !== process.env.MODELLAB_E2E_DATA_IDENTITY) {
    throw new Error("The lab is not using the disposable data folder created for this Playwright run.");
  }
  return path;
}

/** Only workers launched by this runner inherit its data folder. */
export function initialiseDisposableDataDir() {
  if (process.env.TEST_WORKER_INDEX === undefined) {
    const path = mkdtempSync(join(realpathSync(tmpdir()), "modellab-e2e-"));
    process.env.MODELLAB_E2E_DATA = path;
    process.env.MODELLAB_E2E_DATA_IDENTITY = directoryIdentity(path);
    process.env.MODELLAB_E2E_RUNNER_PID = String(process.pid);
  }
  return assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
}
