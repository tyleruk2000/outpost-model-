import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { CLIPSEG_EXAMPLE } from "../../content/hubLesson/clipsegExample";
import { SAM3_EXAMPLE } from "../../content/hubLesson/sam3Example";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { LineExplainer, measuredFromStages } from "./LineExplainer";

const listbox = () => screen.getByRole("listbox", { name: /CLIPSeg’s example/ });
const panel = () => screen.getByRole("region", { name: /^Explanation of line/ });

it("shows the example as a list of lines, numbered as in the library's file, grouped by the four things such an example does", () => {
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  const list = listbox();
  expect(list).toHaveAttribute("tabindex", "0");
  const groups = within(list).getAllByRole("group").map((group) => group.getAttribute("aria-label"));
  expect(groups).toEqual(["Load: the libraries, the processor and the model", "Prepare the inputs", "Call the model"]);
  const options = within(list).getAllByRole("option");
  expect(options).toHaveLength(CLIPSEG_EXAMPLE.explanations.length);
  expect(options[0]).toHaveAccessibleName("Line 1251: import torch");
  expect(options[0]).toHaveAttribute("aria-selected", "true");
  expect(within(list).getByRole("option", { name: "Lines 1264 to 1265: with torch.inference_mode(): outputs = model(**inputs)" })).toBeInTheDocument();
  // Blank lines keep their numbers in the code but are not choices.
  expect(list).toHaveTextContent("1254");
  expect(within(list).queryByRole("option", { name: /^Line 1254/ })).toBeNull();
});

it("marks the printed line as what the library's example prints, not as code", async () => {
  const user = userEvent.setup();
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  const printed = within(listbox()).getByRole("option", { name: "Line 1269, printed by the library’s example: torch.Size([3, 352, 352])" });
  expect(printed).toHaveTextContent("The library’s example prints this");
  expect(printed.querySelector("code")).toBeNull();
  await user.click(printed);
  expect(panel()).toHaveTextContent("What this shows");
  expect(panel()).not.toHaveTextContent("What goes in");
});

it("moves through the lines with the arrow keys, Home and End, and the explanation follows", async () => {
  const user = userEvent.setup();
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  const list = listbox();
  list.focus();
  expect(panel()).toHaveAccessibleName("Explanation of line 1251");
  await user.keyboard("{ArrowDown}");
  const second = within(list).getByRole("option", { name: /^Line 1252:/ });
  expect(second).toHaveAttribute("aria-selected", "true");
  expect(list).toHaveAttribute("aria-activedescendant", second.id);
  expect(panel()).toHaveAccessibleName("Explanation of line 1252");
  expect(panel()).toHaveTextContent("AutoProcessor");
  await user.keyboard("{End}");
  expect(panel()).toHaveAccessibleName("Explanation of line 1269");
  await user.keyboard("{ArrowDown}");
  expect(panel()).toHaveAccessibleName("Explanation of line 1269");
  await user.keyboard("{Home}");
  expect(panel()).toHaveAccessibleName("Explanation of line 1251");
  await user.keyboard("{ArrowUp}");
  expect(panel()).toHaveAccessibleName("Explanation of line 1251");
  await user.keyboard("{ArrowDown}{ArrowDown}{ArrowDown}{Enter}");
  expect(panel()).toHaveAccessibleName("Explanation of line 1255");
  expect(document.activeElement).toBe(list);
});

it("reads out the new line's explanation when the choice changes, and leaves the focus on the code", async () => {
  const user = userEvent.setup();
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  const list = listbox();
  const said = screen.getByRole("status");
  // Nothing is read out until the person chooses a line.
  expect(said).toBeEmptyDOMElement();
  list.focus();
  await user.keyboard("{ArrowDown}");
  expect(said).toHaveTextContent(/^Line 1252\. Why it is there: Transformers examples like this one load two things/);
  expect(said).toHaveTextContent("What it does: Takes two names from the transformers library.");
  expect(said.querySelector("code, a")).toBeNull();
  expect(document.activeElement).toBe(list);
  await user.click(within(list).getByRole("option", { name: /^Line 1269,/ }));
  expect(said).toHaveTextContent(/^Line 1269, printed by the library’s example\. The library’s example prints this/);
});

it("chooses a line by click, and explains it purpose first, in four parts, with its source", async () => {
  const user = userEvent.setup();
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  await user.click(within(listbox()).getByRole("option", { name: /^Line 1262:/ }));
  const shown = panel();
  expect(shown).toHaveAccessibleName("Explanation of line 1262");
  const terms = within(shown).getAllByRole("term").map((term) => term.textContent);
  expect(terms).toEqual(["Why it is there", "What it does", "What goes in", "What comes out", "Where the lab teaches this on its own model", "Checked against"]);
  expect(shown).toHaveTextContent("processing_clipseg.py");
  expect(within(shown).getByRole("link", { name: /^Tokenisers/ })).toHaveAttribute("href", "/tokenisers");
  await expectGlossaryAtFirstUseSoon();
});

it.each([CLIPSEG_EXAMPLE, SAM3_EXAMPLE])("links each of $model's explanations' terms to the glossary at their first use in it", async (example) => {
  const user = userEvent.setup();
  renderWithApp(<LineExplainer example={example} />);
  for (const option of within(screen.getByRole("listbox")).getAllByRole("option")) {
    await user.click(option);
    await expectGlossaryAtFirstUseSoon();
  }
});

it("shows only what the source says until a run is given, then the run's measured shapes and when", async () => {
  const user = userEvent.setup();
  const { unmount } = renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  await user.click(within(listbox()).getByRole("option", { name: /^Line 1267:/ }));
  expect(panel()).toHaveTextContent("[3, 352, 352]");
  expect(panel()).not.toHaveTextContent(/from your run/i);
  unmount();

  const measured = measuredFromStages([
    { name: "prepare", shapes: { input_ids: [3, 4], attention_mask: [3, 4], pixel_values: [3, 3, 352, 352] }, dtypes: { input_ids: "int64", attention_mask: "int64", pixel_values: "float32" } },
    { name: "call", shapes: { logits: [3, 352, 352] }, dtypes: { logits: "float32" } },
  ]);
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} measured={measured} measuredAt="14:02" />);
  await user.click(within(listbox()).getByRole("option", { name: /^Line 1267:/ }));
  const comesOut = within(panel()).getByRole("definition", { name: "What comes out" });
  expect(comesOut).toHaveTextContent("From your run at 14:02");
  expect(comesOut).toHaveTextContent("logits float32 [3, 352, 352]");
  await user.click(within(listbox()).getByRole("option", { name: /^Line 1262:/ }));
  expect(within(panel()).getByRole("definition", { name: "What comes out" })).toHaveTextContent("pixel_values float32 [3, 3, 352, 352]");
});

it("says SAM 3's example is not run in the lab and shows no shapes for it", async () => {
  const user = userEvent.setup();
  renderWithApp(<LineExplainer example={SAM3_EXAMPLE} />);
  const list = screen.getByRole("listbox", { name: /SAM 3’s example.*not run in the lab/ });
  expect(within(list).getAllByRole("group").map((group) => group.getAttribute("aria-label"))).toEqual([
    "Load: the libraries, the processor and the model", "Prepare the inputs", "Call the model",
    "Use the output: turn it into something useful",
  ]);
  expect(within(list).getAllByRole("option")[0]).toHaveAccessibleName("Line 45: from transformers import Sam3Processor, Sam3Model");
  await user.click(within(list).getByRole("option", { name: /^Line 70:/ }));
  expect(panel()).toHaveTextContent("Not run in the lab: shapes are not shown because the lab has not run it.");
  expect(panel()).not.toHaveTextContent(/from your run/i);
});

it("puts the explanation after the code, so a narrow screen shows it below", () => {
  renderWithApp(<LineExplainer example={CLIPSEG_EXAMPLE} />);
  expect(listbox().compareDocumentPosition(panel()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(listbox()).toHaveAttribute("aria-controls", panel().id);
});
