/** The Tokenisers screen: the list at `/tokenisers`, one tokeniser at `/tokenisers/<id>`. */

import { lazy, Suspense } from "react";
import { Route, Routes } from "react-router";
import { NotFound } from "../../app/Placeholder";
import { Loading } from "../../components/StateViews";
import { TokeniserProgressProvider } from "./progress";
import { TokeniserDetail } from "./TokeniserDetail";
import { TokeniserList } from "./TokeniserList";
import "./tokenisers.css";

const TokeniserCompare = lazy(() => import("./compare/TokeniserCompare").then(module => ({ default: module.TokeniserCompare })));

export function TokenisersScreen() {
  return (
    <TokeniserProgressProvider>
      <Routes>
        <Route index element={<TokeniserList />} />
        <Route path="compare" element={<Suspense fallback={<Loading label="Opening tokeniser comparison" />}><TokeniserCompare /></Suspense>} />
        <Route path=":id" element={<TokeniserDetail />} />
        <Route path="*" element={<NotFound destination="/tokenisers" returnLabel="Back to tokenisers" />} />
      </Routes>
    </TokeniserProgressProvider>
  );
}
