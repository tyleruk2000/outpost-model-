import { fireEvent, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { LIMITS } from "../test/fakes";
import { expectEveryControlExplained } from "../test/explained";
import { renderWithApp } from "../test/render";
import { EXACT_IN_A_BROWSER, GenerationSettings, type GenerationValues } from "./GenerationSettings";

function Harness({ onValues, onValid, vocabSize }: { onValues: (values: GenerationValues) => void; onValid: (valid: boolean) => void; vocabSize?: number }) {
  const [values, setValues] = useState<GenerationValues>({ temperature: 1, topK: 0, seed: 0, maxNewTokens: 100 });
  return <GenerationSettings values={values} limits={LIMITS.generation.gpt} seedCeiling={EXACT_IN_A_BROWSER} vocabSize={vocabSize}
    onValidityChange={onValid}
    onChange={changes => setValues(old => { const next = { ...old, ...changes }; onValues(next); return next; })} />;
}

const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

describe("GenerationSettings", () => {
  it("takes a value within the server's limits as it is typed", () => {
    const onValues = vi.fn();
    renderWithApp(<Harness onValues={onValues} onValid={() => undefined} />);
    type("Temperature", "100");
    type("Maximum new tokens", "500");
    expect(onValues).toHaveBeenLastCalledWith(expect.objectContaining({ temperature: 100, maxNewTokens: 500 }));
    expect(screen.queryByRole("alert")).toBeNull();
    expectEveryControlExplained();
  });

  it("keeps a refused value in the field, says why and reports the settings invalid, instead of clamping", () => {
    const onValues = vi.fn();
    const onValid = vi.fn();
    renderWithApp(<Harness onValues={onValues} onValid={onValid} />);
    type("Temperature", "150");
    expect(screen.getByLabelText("Temperature")).toHaveValue(150);
    expect(screen.getByLabelText("Temperature")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("alert")).toHaveTextContent("The temperature must be from 0 to 100; the server refuses 150.");
    expect(onValues).not.toHaveBeenCalled();
    expect(onValid).toHaveBeenLastCalledWith(false);
    type("Temperature", "2");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(onValid).toHaveBeenLastCalledWith(true);
  });

  it("refuses a reply length beyond the server's 500 and an empty one", () => {
    renderWithApp(<Harness onValues={() => undefined} onValid={() => undefined} />);
    type("Maximum new tokens", "501");
    expect(screen.getByRole("alert")).toHaveTextContent("from 1 to 500");
    type("Maximum new tokens", "");
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a number of new tokens from 1 to 500.");
  });

  it("says a seed beyond what the page can count exactly is refused, and why", () => {
    renderWithApp(<Harness onValues={() => undefined} onValid={() => undefined} />);
    type("Seed", "9007199254740992");
    expect(screen.getByRole("alert")).toHaveTextContent("This page takes a seed up to 9,007,199,254,740,991: beyond it a browser cannot hold a whole number exactly.");
  });

  it("sends a top-k above the vocabulary as typed, saying it keeps every token", () => {
    const onValues = vi.fn();
    renderWithApp(<Harness onValues={onValues} onValid={() => undefined} vocabSize={65} />);
    type("Top-k", "100");
    expect(onValues).toHaveBeenLastCalledWith(expect.objectContaining({ topK: 100 }));
    expect(screen.getByText("The vocabulary has 65 tokens, so this keeps every token, as 0 does.")).toBeInTheDocument();
    type("Top-k", "");
    expect(onValues).toHaveBeenLastCalledWith(expect.objectContaining({ topK: 0 }));
  });
});
