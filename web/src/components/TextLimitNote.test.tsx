import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { utf8Length } from "./format";
import { fitsTextLimit, TextLimitNote, textLimitProblem } from "./TextLimitNote";

const prompt = { bytes: 4096, characters: null };

describe("text limits counted in bytes, as the server counts them", () => {
  it("counts UTF-8 bytes, not characters", () => {
    expect([utf8Length("a"), utf8Length("é"), utf8Length("あ"), utf8Length("🙂")]).toEqual([1, 2, 3, 4]);
  });

  it("takes text at the byte limit and refuses one byte more, even when the characters fit", () => {
    const atLimit = "あ".repeat(1365) + "a"; // 1,366 characters, 4,096 bytes
    expect(fitsTextLimit(atLimit, prompt)).toBe(true);
    expect(fitsTextLimit(atLimit + "a", prompt)).toBe(false);
    expect(textLimitProblem("あ".repeat(1366), prompt)).toBe(
      "Shorten it by 2 bytes: the server takes up to 4,096 bytes. A letter outside plain English takes 2 to 4 bytes.");
  });

  it("checks characters too where the server counts both", () => {
    const question = { bytes: 8192, characters: 2048 };
    expect(textLimitProblem("a".repeat(2049), question)).toBe("Shorten it by 1 character: the server takes up to 2,048 characters.");
  });

  it("shows N of M bytes in plain words, as an alert only when over", () => {
    const { rerender } = render(<TextLimitNote id="n" text="héllo" limit={prompt} />);
    expect(screen.getByText("6 of 4,096 bytes")).not.toHaveAttribute("role");
    rerender(<TextLimitNote id="n" text={"é".repeat(2049)} limit={prompt} />);
    expect(screen.getByRole("alert")).toHaveTextContent("4,098 of 4,096 bytes. Shorten it by 2 bytes");
  });
});
