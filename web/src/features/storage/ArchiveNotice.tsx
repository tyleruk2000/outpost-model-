import { Link } from "react-router";
import type { RunInfo } from "../../api/types";

export function archiveOffline(run: RunInfo | undefined): boolean {
  return run?.checkpoint_location_connected === false || (run?.archived === true && run.archive_connected === false);
}

/** The charts and settings can still be read without the drive. */
export function ArchiveNotice({ run, restore = false }: { run: RunInfo; restore?: boolean }) {
  if (run.checkpoint_location_connected != null) return <p className="note" role="status">
    Saved weights on {String(run.config.checkpoint_location_name ?? "the selected location")}. {run.checkpoint_location_connected
      ? "Connected. You can open the saved steps here." : "Disconnected. Your run history stays here. Reconnect the original folder to open or continue from a saved step."}{" "}
    <Link to="/storage">Open Storage</Link>
  </p>;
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
