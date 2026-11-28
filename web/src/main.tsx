import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app/App";
import { applyTheme, storedTheme } from "./app/theme";
import "./app/tokens.css";
import "./app/base.css";
import "./app/controls.css";

// Before the first render, so a chosen theme shows from the start, with no flash.
applyTheme(storedTheme());

const root = document.getElementById("root");
if (!root) throw new Error("The page has no #root element.");
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
