/** A link to one of the newest run's own screens: its page, One step, Explore or Chat. */
import { Link } from "react-router";
import type { RunInfo } from "../../../api/types";

const PLACES = {
  "page": { href: (id: string) => `/runs/${id}`, where: "its page" },
  "one-step": { href: (id: string) => `/runs/${id}/one-step`, where: "One step" },
  "explore": { href: (id: string) => `/explore?run=${id}`, where: "Explore" },
  "chat": { href: (id: string) => `/chat?run=${id}`, where: "Chat" },
} as const;

export function RunLink({ run, view, label }: { run: RunInfo; view: keyof typeof PLACES; label: string }) {
  const place = PLACES[view];
  return <p className="course-widget">
    <Link className="button" to={place.href(encodeURIComponent(run.id))}>{label}</Link>
    <span className="course-widget__note">Opens {place.where} for your newest run trained from scratch, {run.step.toLocaleString("en-GB")} updates. Come back with the strip at the top, or the browser's Back.</span>
  </p>;
}
