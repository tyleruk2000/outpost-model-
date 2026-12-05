import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import type { RunInfo } from "../api/types";
import { componentsControls } from "../content/controls/components";
import { expectEveryControlExplained } from "../test/explained";
import { runPrivacyWarning, usePrivateModelConsent } from "./PrivateModelConsent";

/** The help's glossary link needs a router. */
const inRouter = (ui: ReactElement) => <MemoryRouter>{ui}</MemoryRouter>;

const run: RunInfo = {
  id: "aaaaaaaaaaaa",
  kind: "gpt",
  config: { trained_on: { dataset_id: "bbbbbbbbbbbb", dataset_name: "Harbour notes", dataset_private: true } },
  status: "finished",
  step: 3,
  total_steps: 3,
  error: null,
  created_at: "",
  checkpoints: [0, 3],
  last_train_loss: null,
  last_val_loss: null,
};

function ModelChoice({ selectedRun }: { selectedRun: RunInfo }) {
  const consent = usePrivateModelConsent(selectedRun.id, runPrivacyWarning(selectedRun));
  return <>{consent.notice}<button disabled={consent.blocked}>Use checkpoint</button></>;
}

it("describes the private input before and after training and keeps consent scoped to the run", async () => {
  const user = userEvent.setup();
  const initialSave = { ...run, step: 0, checkpoints: [0] };
  const initial = render(inRouter(<ModelChoice selectedRun={initialSave} />));
  const consent = () => screen.getByRole("checkbox", { name: "Use this private model" });
  const useCheckpoint = () => screen.getByRole("button", { name: "Use checkpoint" });
  const warning = "This run uses the private dataset “Harbour notes”. A model trained on it may repeat parts of its writing word for word.";
  // The warning first, then the registry's short line for the checkbox.
  const description = `${warning} ${componentsControls["components.private_model.consent"].short}`;

  expect(consent()).toHaveAccessibleDescription(description);
  expectEveryControlExplained();
  expect(consent()).not.toBeChecked();
  expect(useCheckpoint()).toBeDisabled();
  await user.tab();
  expect(consent()).toHaveFocus();
  await user.keyboard(" ");
  expect(useCheckpoint()).toBeEnabled();

  initial.rerender(inRouter(<ModelChoice selectedRun={run} />));
  expect(consent()).toHaveAccessibleDescription(description);
  expect(consent()).toBeChecked();
  await user.keyboard(" ");
  expect(useCheckpoint()).toBeDisabled();

  initial.unmount();
  render(inRouter(<ModelChoice selectedRun={run} />));
  expect(consent()).not.toBeChecked();
  expect(useCheckpoint()).toBeDisabled();
});
