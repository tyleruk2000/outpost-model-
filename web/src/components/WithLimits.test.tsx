import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp, testQueryClient } from "../test/render";
import { WithLimits } from "./WithLimits";

const show = () => <WithLimits>{limits => <p>Temperature up to {String(limits.generation.gpt.temperature.maximum)}</p>}</WithLimits>;

describe("WithLimits", () => {
  it("reads the server's limits, then draws the fields with them", async () => {
    fakeFetch({});
    renderWithApp(show(), { client: testQueryClient({ limits: false }) });
    expect(screen.getByRole("status")).toHaveTextContent("Reading the server's limits…");
    expect(await screen.findByText("Temperature up to 100")).toBeInTheDocument();
  });

  it("shows the server's error, with a retry, when the limits cannot be read", async () => {
    fakeFetch({ "/api/limits": { status: 500, body: { error: { code: "internal_error", message: "Something went wrong.", hint: null } } } });
    renderWithApp(show(), { client: testQueryClient({ limits: false }) });
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong.");
    expect(screen.queryByText(/Temperature up to/)).toBeNull();
  });
});
