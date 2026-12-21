/** How the lesson writes its recorded sizes and dates. */
import { formatBytes } from "../../components/format";

/**
 * A model's size as the lesson states it, in decimal units with enough figures to tell
 * the pinned files apart: "604.6 MB", "3.44 GB"; under a megabyte as the lab writes it.
 */
export function modelSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  return formatBytes(bytes);
}

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/** A recorded date ("2026-12-20") as "20 December 2026", whatever the browser's time zone. */
export function recordedDate(iso: string): string {
  const [year, month, day] = iso.split("-").map(Number);
  if (!year || !month || !day || month > 12) return iso;
  return `${day} ${MONTHS[month - 1]} ${year}`;
}

/** The first 8 characters of a revision, as the Hub shows a commit. */
export const shortRevision = (revision: string) => revision.slice(0, 8);
