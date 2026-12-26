import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { DatasetInfo } from "../api/types";
import { renderWithApp } from "../test/render";
import { UnavailableDatasets } from "./DatasetPickerOptions";

const base = { id: "aaaaaaaaaaaa", name: "Books", status: "building" } as DatasetInfo;
const failed = { ...base, id: "bbbbbbbbbbbb", name: "Draft", status: "failed" } as DatasetInfo;

describe("UnavailableDatasets", () => {
  it("counts one dataset in the singular, with a space before its link", () => {
    const { container } = renderWithApp(<UnavailableDatasets items={[base]} />);
    expect(container).toHaveTextContent(/^1 more dataset cannot be used now\. Books \(Building\)$/);
  });

  it("counts several in the plural", () => {
    const { container } = renderWithApp(<UnavailableDatasets items={[base, failed]} />);
    expect(container).toHaveTextContent(/^2 more datasets cannot be used now\. Books \(Building\) · Draft \(Failed\)$/);
    expect(screen.getByRole("link", { name: "Draft (Failed)" })).toHaveAttribute("href", "/datasets/bbbbbbbbbbbb");
  });

  it("lists them without a count when no dataset can be chosen", () => {
    const { container } = renderWithApp(<UnavailableDatasets items={[base]} hasReady={false} />);
    expect(container).toHaveTextContent(/^Books \(Building\)$/);
  });
});
