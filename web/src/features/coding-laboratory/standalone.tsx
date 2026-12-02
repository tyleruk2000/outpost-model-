import { createRoot } from "react-dom/client";
import "../../app/tokens.css";
import "../../app/base.css";
import "../../app/controls.css";
import { CodingLaboratory } from "./CodingLaboratory";

const localRunner = location.hostname === "127.0.0.1" &&
  document.querySelector<HTMLMetaElement>('meta[name="coding-helper"]')?.content === "active";
createRoot(document.getElementById("root")!).render(<CodingLaboratory localRunner={localRunner} />);
