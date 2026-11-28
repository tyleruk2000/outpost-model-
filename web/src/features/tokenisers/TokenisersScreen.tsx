/** The Tokenisers screen: the list at `/tokenisers`, one tokeniser at `/tokenisers/<id>`. */

import { Route, Routes } from "react-router";
import { TokeniserProgressProvider } from "./progress";
import { TokeniserDetail } from "./TokeniserDetail";
import { TokeniserList } from "./TokeniserList";
import "./tokenisers.css";

export function TokenisersScreen() {
  return (
    <TokeniserProgressProvider>
      <Routes>
        <Route index element={<TokeniserList />} />
        <Route path=":id" element={<TokeniserDetail />} />
      </Routes>
    </TokeniserProgressProvider>
  );
}
