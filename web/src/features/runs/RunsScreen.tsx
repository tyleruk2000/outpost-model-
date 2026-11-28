/** The Runs screen: every run at `/runs`, one run, live, at `/runs/<id>`. */

import { Route, Routes } from "react-router";
import { RunList } from "./RunList";
import { RunView } from "./RunView";
import "./runs.css";

export function RunsScreen() {
  return (
    <Routes>
      <Route index element={<RunList />} />
      <Route path=":id" element={<RunView />} />
    </Routes>
  );
}
