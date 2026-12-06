/** A link to one of the newest run's own screens: its page, or One step. */
import { Link } from "react-router";
import type { RunInfo } from "../../../api/types";

export function RunLink({ run, view, label }: { run: RunInfo; view: "page" | "one-step"; label: string }) {
  const href = `/runs/${encodeURIComponent(run.id)}${view === "one-step" ? "/one-step" : ""}`;
  return <p className="course-widget">
    <Link className="button" to={href}>{label}</Link>
    <span className="course-widget__note">Opens your newest run trained from scratch, {run.step.toLocaleString("en-GB")} updates. Come back with the strip at the top, or the browser's Back.</span>
  </p>;
}
