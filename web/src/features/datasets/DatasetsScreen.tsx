/** The Datasets screen: the list at `/datasets`, one dataset at `/datasets/<id>`. */

import { Route, Routes } from "react-router";
import { NotFound } from "../../app/Placeholder";
import { DatasetDetail } from "./DatasetDetail";
import { DatasetList } from "./DatasetList";
import { OneFormat } from "./OneFormat";
import "./datasets.css";

export function DatasetsScreen() {
  return (
    <div className="datasets-screen">
      <Routes>
        <Route index element={<DatasetList />} />
        <Route path="one-format" element={<OneFormat />} />
        <Route path=":id" element={<DatasetDetail />} />
        <Route path="*" element={<NotFound destination="/datasets" returnLabel="Back to datasets" />} />
      </Routes>
    </div>
  );
}
