import { fireEvent, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { useLocation } from "react-router";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { TinyEvidence } from "./TinyEvidence";
import type { Trace } from "./types";

const initial: Trace = {
  step: 0, run_id: "tiny", revision: "initial", source_revision: null,
  weight_bytes: 40, optimiser_bytes: 0, activation_bytes: 0,
  parameters: {
    "tok_emb.weight": { shape: [2, 2], after: [-2, 1, 0, -1] },
    "pos_emb.weight": { shape: [3, 2], after: [0, 1, 2, 3, 4, 5] },
  },
};

it("leads with starting weights and opens the feed-forward structure from its lesson and Explore", () => {
  renderWithApp(<TinyEvidence trace={{...initial,parameters:{...initial.parameters,
    "blocks.0.mlp.fc.weight":{shape:[3,2],after:[1,2,3,4,5,6]},
    "blocks.0.mlp.proj.weight":{shape:[2,3],after:[6,5,4,3,2,1]},
  }}} depth="Beginner"/>);
  const saved = screen.getByRole("region", {name:"Saved weight evidence"});
  expect(saved).toHaveTextContent("tok_emb.weight");
  expect(saved).toHaveTextContent("-2");
  expect(screen.queryByRole("region",{name:"Feed-forward network connections"})).not.toBeInTheDocument();
  expect(screen.queryByRole("button",{name:"View network connections"})).not.toBeInTheDocument();
  expect(screen.getByRole("button",{name:"Learn"})).toHaveAttribute("aria-pressed","true");
  fireEvent.change(screen.getByLabelText("Lesson"),{target:{value:"9"}});
  expect(screen.getByRole("heading",{name:"Feed-forward networks"})).toBeVisible();
  expect(screen.getByText(/The lesson is available; the missing part/)).toBeVisible();
  expect(screen.getByRole("heading",{name:/2 → 3 → 2/})).toBeVisible();
  expect(screen.getByText(/No sentence is flowing through this diagram/)).toBeVisible();
  fireEvent.click(screen.getByRole("button",{name:"Explore"}));
  const network = screen.getByRole("region", {name:"Network diagram"});
  fireEvent.click(within(network).getByRole("button", {name:"GELU"}));
  expect(screen.getByRole("table",{name:"Saved coefficients for the selected feature"})).toHaveTextContent("Saved weight");
  expect(screen.getByRole("combobox",{name:"Parameter"})).toHaveValue("blocks.0.mlp.fc.weight");
  expectEveryControlExplained();
});

it("keeps completed checkpoint lessons available and opens actual weights from a gradient lesson",()=>{
  renderWithApp(<TinyEvidence trace={{...initial,step:32,observation:"checkpoint"}} depth="Beginner"/>);
  expect(screen.queryByText(/without a recorded lesson/)).not.toBeInTheDocument();
  expect(screen.queryByRole("button",{name:"Pin this reading"})).not.toBeInTheDocument();
  expect(screen.getByRole("region",{name:"Saved weight evidence"})).toHaveTextContent(/saved weights.*without a recorded training example/i);
  fireEvent.click(screen.getByRole("button",{name:"Read the saved weight table"}));
  expect(screen.getByLabelText("Inspect complete arrays")).toHaveFocus();
  expect(screen.getByRole("group",{name:/Saved weight heatmap/})).toBeVisible();
  fireEvent.click(screen.getByRole("button",{name:"Learn"}));
  fireEvent.change(screen.getByLabelText("Lesson"),{target:{value:"16"}});
  fireEvent.click(screen.getByRole("button",{name:"Inspect these numbers"}));
  expect(screen.getByRole("group",{name:/Saved weight heatmap/})).toBeVisible();
});

const captured: Trace = {
  ...initial, step: 1, revision: "captured", source_revision: "initial",
  inputs: [0, 1], targets: [1, 0], vocabulary: ["a", "b"],
  loss: 1.5, after_loss: 0.5, position_loss: [2, 1],
  parameters: {
    ...initial.parameters,
    "tok_emb.weight": { shape: [2, 2], before: [-2, 1, 0, -1], after: [-1.75, 1, 0, -1.25],
      gradient: [-3, 2, 0, 1], gradient_clipped: [-1.5, 1, 0, 0.5] },
  },
  forward: {
    attention: { shape: [1, 1, 2, 2], values: [1, 0, 0.75, 0.25] },
    excluded: { shape: [1, 1, 2, 2], values: [0, 1, 0, 0] },
    probabilities: { shape: [1, 2, 2], values: [0.9, 0.1, 0.5, 0.5] },
    mlp_activation: { shape: [1, 2, 3], values: [-1, 0, 1, -2, 0, 2] },
  },
  after_probabilities: { shape: [1, 2, 2], values: [0.7, 0.3, 0.8, 0.2] },
};

it("opens the tied token table or the position table from the starting model diagram", () => {
  renderWithApp(<TinyEvidence trace={initial} depth="Beginner" />);
  fireEvent.click(screen.getByRole("button",{name:"Inspect"}));
  const network = screen.getByRole("region", { name: "Network diagram" });
  expect(within(network).getByRole("button", { name: /Position embedding/ })).toHaveTextContent("3 × 2");
  fireEvent.click(within(network).getByRole("button", { name: /Position embedding/ }));
  expect(screen.getByRole("group", { name: /Saved weight.*3 by 2/ })).toBeInTheDocument();
  expect(screen.getByLabelText("Parameter")).toHaveValue("pos_emb.weight");
  fireEvent.click(within(network).getByRole("button", { name: /Tied output projection/ }));
  expect(screen.getByLabelText("Parameter")).toHaveValue("tok_emb.weight");
  fireEvent.click(screen.getByRole("button", { name: "Predictions" }));
  expect(screen.getByText(/No training capture at step 0/)).toBeVisible();
  expect(screen.queryByRole("list", { name: /Prediction candidates/ })).not.toBeInTheDocument();
});

it("uses one signed scale for both weight maps and a separate scale for their actual differences", () => {
  renderWithApp(<TinyEvidence trace={captured} depth="Beginner" />);
  fireEvent.click(screen.getByRole("button",{name:"Inspect"}));
  expect(screen.getByRole("img", { name: /Colour scale from -2 to 2.*Before and after/ })).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /Colour scale from -0.25 to 0.25.*Difference/ })).toBeInTheDocument();
  const deltaMap = screen.getByRole("group", { name: /Difference heatmap/ });
  fireEvent.keyDown(deltaMap, { key: "ArrowDown" });
  fireEvent.keyDown(deltaMap, { key: "ArrowRight" });
  fireEvent.keyDown(deltaMap, { key: "Enter" });
  const values = screen.getByRole("region", { name: "Selected weight" });
  expect(within(values).getByText("-0.25")).toBeInTheDocument();
  expect(within(values).getByText("-1.25")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Gradients" }));
  const gradients = screen.getByRole("region", { name: "Selected gradient" });
  expect(within(gradients).getByText("0.5")).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /Gradient distribution/ })).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "Gradient distribution after clipping" })).toBeInTheDocument();
});

it("uses zero-based heatmap coordinates and keeps the sign of a saved zero", () => {
  renderWithApp(<TinyEvidence trace={{ ...initial, parameters: { ...initial.parameters,
    "tok_emb.weight": { shape: [2, 2], after: [-2, -0, 0, -1] },
  } }} depth="Technical" />);
  fireEvent.click(screen.getByRole("button",{name:"Inspect"}));
  const map = screen.getByRole("group", { name: /Saved weight heatmap/ });
  fireEvent.keyDown(map, { key: "ArrowRight" });
  expect(screen.getByTestId("heatmap-readout")).toHaveTextContent("Token 0 → Column 1: -0");
  fireEvent.keyDown(map, { key: "Enter" });
  const selected = screen.getByRole("region", { name: "Selected weight" });
  expect(selected).toHaveTextContent("Selected [0, 1]");
  expect(within(selected).getByText("-0")).toBeInTheDocument();
  const row = screen.getByRole("button", { name: "Select [0, 1]" }).closest("tr")!;
  expect(within(row).getByText("-0")).toBeInTheDocument();
});

it("links the captured token ID and position to their own embedding rows", () => {
  renderWithApp(<TinyEvidence trace={{ ...captured, inputs: [1, 0], targets: [0,1] }} depth="Beginner" />);
  fireEvent.click(screen.getByRole("button",{name:"Inspect"}));
  const selected = screen.getByRole("region", { name: "Selected weight" });
  expect(selected).toHaveTextContent("Selected [1, 0]");
  const map = screen.getByRole("group", { name: /After heatmap/ });
  fireEvent.keyDown(map, { key: "ArrowRight" });
  fireEvent.keyDown(map, { key: "Enter" });
  fireEvent.click(screen.getByRole("button", { name: "Position 1, token 0" }));
  expect(selected).toHaveTextContent("Selected [0, 1]");
  expect(selected).toHaveTextContent('Token 0 "a"');
  fireEvent.click(screen.getByRole("button", { name: /Position embedding/ }));
  expect(screen.getByRole("region", { name: "Selected weight" })).toHaveTextContent("Selected [1, 0]");
});

it("reads a saved causal mask and links the query position to paired predictions and activations", () => {
  renderWithApp(<TinyEvidence trace={captured} depth="Beginner" />);
  fireEvent.click(screen.getByRole("button",{name:"Inspect"}));
  const network = screen.getByRole("region", { name: "Network diagram" });
  fireEvent.click(within(network).getByRole("button", { name: /Causal attention/ }));
  const map = screen.getByRole("group", { name: /Causal attention map/ });
  fireEvent.keyDown(map, { key: "ArrowRight" });
  fireEvent.keyDown(map, { key: "Enter" });
  expect(screen.getByRole("region", { name: "Selected attention cell" })).toHaveTextContent("Blocked by the causal mask");
  fireEvent.keyDown(map, { key: "ArrowDown" });
  fireEvent.keyDown(map, { key: "Enter" });
  expect(screen.getByRole("button", { name: "Position 1, token 1" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("region", { name: "Selected attention cell" })).toHaveTextContent("0.25");
  fireEvent.click(screen.getByRole("button", { name: "Predictions" }));
  const candidates = screen.getByRole("list", { name: /Prediction candidates at position 1/ });
  expect(within(candidates).getByText("80%")).toBeInTheDocument();
  expect(within(candidates).getByText("True next token")).toBeInTheDocument();
  fireEvent.click(within(network).getByRole("button", { name: /GELU/ }));
  const activation = screen.getByRole("group", { name: /GELU activation heatmap.*2 by 3/ });
  fireEvent.keyDown(activation, { key: "ArrowRight" });
  fireEvent.keyDown(activation, { key: "ArrowRight" });
  fireEvent.keyDown(activation, { key: "Enter" });
  expect(screen.getByRole("region", { name: "Selected activation" })).toHaveTextContent("2");
});

it("starts a captured update at the text and keeps the selected occurrence and pinned comparison through modes", () => {
  renderWithApp(<TinyEvidence trace={{...captured, decoded_input_and_final_target:"aba"}} depth="Beginner" />);
  expect(screen.getByRole("button",{name:"Learn"})).toHaveAttribute("aria-pressed","true");
  expect(screen.queryByLabelText("Inspect complete arrays")).not.toBeInTheDocument();
  const summary = screen.getByRole("region",{name:"What happened in this learning step"});
  expect(summary).toHaveTextContent(/Guess before learning.*10%/);
  expect(summary).toHaveTextContent(/same text again.*30%/);
  expect(summary).toHaveTextContent("-2 → -1.75");
  expect(within(summary).queryByText("aba")).not.toBeInTheDocument();
  expect(screen.getByLabelText("Decoded training window")).toHaveTextContent("aba");
  expect(screen.getByText(/Captured Tiny update \d+ · (this window starts (at the first token of|[\d,]+ tokens? into) the training split|where this window starts was not recorded)/)).toBeInTheDocument();
  expect(screen.queryByText(/token offset/)).not.toBeInTheDocument();
  expect(screen.queryByRole("region",{name:"Feed-forward network connections"})).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button",{name:"Position 1, token 1"}));
  expect(screen.getByRole("button",{name:"Position 1, token 1"})).toHaveFocus();
  expect(summary).toHaveTextContent(/same text again.*80%/);
  fireEvent.click(screen.getByRole("button",{name:"Pin this reading"}));
  fireEvent.click(screen.getByRole("button",{name:"Position 0, token 0"}));
  for (const name of ["Explore","Inspect","Learn"]) fireEvent.click(screen.getByRole("button",{name}));
  expect(screen.getByLabelText("Pinned Tiny reading")).toHaveTextContent("position 1");
  expect(screen.getByLabelText("Selected token")).toHaveTextContent("a");
});

it.each([
  ["Final layer norm", "final_normalised_stream", "Final layer norm", 2],
  ["Layer norm", "mlp_input", "MLP layer norm", 8],
  ["Residual add", "block_output", "Second residual add", 14],
] as const)("preserves the map's %s operation in its lesson, pin and inspector", (button, array, label, value) => {
  const tensor = {shape:[1,2,1], values:[value,value+1]};
  renderWithApp(<TinyEvidence trace={{...captured,forward:{...captured.forward,[array]:tensor}}} depth="Beginner"/>);
  fireEvent.click(screen.getByRole("button",{name:"Explore"}));
  const region = screen.getByRole("region",{name:button === "Final layer norm" ? "Network diagram" : "Feed-forward network"});
  fireEvent.click(within(region).getByRole("button", {name:new RegExp(button)}));
  fireEvent.click(screen.getByRole("button",{name:"Learn"}));
  expect(screen.getByRole("region",{name:"What this array does"})).toHaveTextContent(`value ${value}.`);
  fireEvent.click(screen.getByRole("button",{name:"Pin this reading"}));
  expect(screen.getByLabelText("Pinned Tiny reading")).toHaveTextContent(`${label}, column 0`);
  fireEvent.click(screen.getByRole("button",{name:"How was this calculated?"}));
  expect(screen.getByLabelText("Forward array")).toHaveValue(array);
});

it("pins the exact feed-forward neuron chosen by keyboard and opens that captured array in Inspect", () => {
  const trace = {...captured, forward:{...captured.forward, mlp_input:{shape:[1,2,1],values:[10,20]}, mlp_output:{shape:[1,2,1],values:[30,40]}}};
  renderWithApp(<TinyEvidence trace={trace} depth="Beginner"/>);
  fireEvent.change(screen.getByLabelText("Lesson"),{target:{value:"9"}});
  expect(screen.getByRole("region",{name:"Feed-forward network connections"})).toBeVisible();
  fireEvent.keyDown(screen.getByRole("button",{name:"After GELU column 2: 1"}),{key:"Enter"});
  fireEvent.click(screen.getByRole("button",{name:"Pin this reading"}));
  const pinned = screen.getByLabelText("Pinned Tiny reading");
  expect(pinned).toHaveTextContent("GELU activation, column 2");
  expect(pinned).toHaveTextContent("Value 1.");
  expect(pinned).toHaveTextContent("Run tiny, saved step 1");
  fireEvent.click(screen.getByRole("button",{name:"How was this calculated?"}));
  expect(screen.getByLabelText("Forward array")).toHaveValue("mlp_activation");
  expect(screen.getByLabelText("Selected activation")).toHaveTextContent("Selected [0, 0, 2]");
  expect(screen.getByRole("button",{name:"After GELU column 2: 1"})).toHaveAttribute("aria-pressed","true");
});

it("pins a prediction with each ID's token, a rounded chance and short revisions", () => {
  const trace = {...captured, run_id: "0123456789abcdef", revision: "f".repeat(64), source_revision: "e".repeat(64),
    forward: {...captured.forward, probabilities: {shape: [1, 2, 2], values: [0.123456789, 0.876543211, 0.5, 0.5]}}};
  renderWithApp(<TinyEvidence trace={trace} depth="Beginner"/>);
  fireEvent.click(screen.getByRole("button",{name:"Pin this reading"}));
  const pinned = screen.getByLabelText("Pinned Tiny reading");
  expect(pinned).toHaveTextContent('Input ID 0 ("a") → target ID 1 ("b")');
  expect(pinned).toHaveTextContent("Run 012345, saved step 1. Recorded target probability 0.8765 before the update.");
  expect(pinned).toHaveTextContent("Before revision eeeeeeeeeeee. Saved revision ffffffffffff.");
  expect(pinned).not.toHaveTextContent("0123456789abcdef");
  expect(pinned).not.toHaveTextContent("876543211");
});

it("keeps the reading mode and the followed position in the address, so a reload or a shared link returns to them", () => {
  function Address() { return <output data-testid="address">{useLocation().search}</output>; }
  const first = renderWithApp(<><TinyEvidence trace={captured} depth="Beginner" /><Address /></>, { path: "/tiny-laboratory?run=tiny&step=1" });
  expect(screen.getByRole("button", { name: "Learn" })).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(screen.getByRole("button", { name: "Explore" }));
  expect(screen.getByTestId("address")).toHaveTextContent("?run=tiny&step=1&mode=explore");
  fireEvent.click(screen.getByRole("button", { name: "Learn" }));
  expect(screen.getByTestId("address").textContent).toBe("?run=tiny&step=1");
  first.unmount();
  renderWithApp(<><TinyEvidence trace={captured} depth="Beginner" /><Address /></>, { path: "/tiny-laboratory?run=tiny&step=1&mode=inspect&position=1" });
  expect(screen.getByRole("button", { name: "Inspect" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("region", { name: "Inspect complete arrays" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Learn" }));
  expect(screen.getByTestId("address").textContent).toBe("?run=tiny&step=1&position=1");
  expect(screen.getByText(/We follow position 1\./)).toBeVisible();
});

it("writes the save's learning rate as a plain decimal (lab-1tt)", () => {
  renderWithApp(<TinyEvidence trace={{ ...captured, lr: 0.0029985422529712845, grad_norm: 1.5, clip: 1 }} depth="Beginner" />);
  fireEvent.click(screen.getByText("How to read this save"));
  expect(screen.getByText(/^Learning rate/)).toHaveTextContent(/^Learning rate 0\.003 · Combined gradient size/);
});

it("ignores a mode or position in the address that this trace cannot show", () => {
  renderWithApp(<TinyEvidence trace={captured} depth="Beginner" />, { path: "/tiny-laboratory?mode=wrong&position=9" });
  expect(screen.getByRole("button", { name: "Learn" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText(/We follow position 0\./)).toBeVisible();
});
