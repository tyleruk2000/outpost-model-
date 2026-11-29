import { Link } from "react-router";
import type { RunInfo } from "../../api/types";

export function archiveOffline(run: RunInfo | undefined): boolean {
  return run?.archived === true && run.archive_connected === false;
}

/** The charts and settings can still be read without the drive. */
export function ArchiveNotice({ run, restore = false }: { run: RunInfo; restore?: boolean }) {
  if (!run.archived) return null;
  const offline = archiveOffline(run);
  return <p className="note">
    <strong>{offline ? "Archive not connected." : "Archived run."}</strong>{" "}
    {offline
      ? "Reconnect the original archive to open this run’s saved steps. Its charts and settings are still available."
      : "Opening this run’s saved steps reads from the archive and can take longer."}{" "}
    {restore && "Restore the run before continuing training or opening One step. "}
    <Link to="/storage">Open Storage</Link>
  </p>;
}
