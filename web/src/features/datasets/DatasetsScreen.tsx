/** The Datasets screen: the list at `/datasets`, one dataset at `/datasets/<id>`. */

import { Route, Routes } from "react-router";
import { DatasetDetail } from "./DatasetDetail";
import { DatasetList } from "./DatasetList";
import "./datasets.css";

export function DatasetsScreen() {
  return (
    <div className="datasets-screen">
      <Routes>
        <Route index element={<DatasetList />} />
        <Route path=":id" element={<DatasetDetail />} />
      </Routes>
    </div>
  );
}
