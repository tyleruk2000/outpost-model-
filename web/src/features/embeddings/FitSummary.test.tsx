import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import type { EmbeddingInputEvidence } from "../../api/types";
import { renderWithApp } from "../../test/render";
import { FitSummary } from "./FitSummary";

it("counts the fitted table's one padding entry and one unknown token in the glossary's words", () => {
  const evidence = { vocab_size: 42, splits: { train: { passages: 9 } }, eligible_training_queries: 7, used_training_passages: 6 } as unknown as EmbeddingInputEvidence;
  renderWithApp(<FitSummary evidence={evidence} />);
  // server/modellab/model/encoder.py: the character table's unknown ID plus one padding ID.
  expect(screen.getByText(/^42 entries/)).toHaveTextContent("42 entries in the fitted character table, including one padding entry and one unknown token.");
});
