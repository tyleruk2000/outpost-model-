/**
 * The Runs screen: every run at `/runs`, runs side by side at `/runs/compare?ids=…`, one run, live, at `/runs/<id>`,
 * one of its training steps in slow motion at `/runs/<id>/one-step`, and its saved steps played in order at
 * `/runs/<id>/timeline`.
 */

import { Route, Routes } from "react-router";
import { NotFound } from "../../app/Placeholder";
import { CompareRuns } from "./CompareRuns";
import { OneStep } from "./OneStep";
import { RunList } from "./RunList";
import { RunView } from "./RunView";
import { Timeline } from "./Timeline";
import "./runs.css";

export function RunsScreen() {
  return (
    <Routes>
      <Route index element={<RunList />} />
      <Route path="compare" element={<CompareRuns />} />
      <Route path=":id" element={<RunView />} />
      <Route path=":id/one-step" element={<OneStep />} />
      <Route path=":id/timeline" element={<Timeline />} />
      <Route path="*" element={<NotFound destination="/runs" returnLabel="Back to runs" />} />
    </Routes>
  );
}
