/**
 * The Runs screen: every run at `/runs`, runs side by side at `/runs/compare?ids=…`, one run, live, at `/runs/<id>`,
 * and one of its training steps in slow motion at `/runs/<id>/one-step`.
 */

import { Route, Routes } from "react-router";
import { CompareRuns } from "./CompareRuns";
import { OneStep } from "./OneStep";
import { RunList } from "./RunList";
import { RunView } from "./RunView";
import "./runs.css";

export function RunsScreen() {
  return (
    <Routes>
      <Route index element={<RunList />} />
      <Route path="compare" element={<CompareRuns />} />
      <Route path=":id" element={<RunView />} />
      <Route path=":id/one-step" element={<OneStep />} />
    </Routes>
  );
}
