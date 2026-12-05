import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import { expectEveryControlExplained } from "../test/explained";
import { Empty, ErrorState, Loading } from "./StateViews";

describe("ErrorState", () => {
  it("shows the server's message and hint", () => {
    const error = new ApiError({
      status: 409,
      code: "run_in_progress",
      message: "The run abc is still training; only one run trains at a time.",
      hint: "Wait for it to finish, or stop it, then try again.",
    });
    render(<ErrorState error={error} />);
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("The run abc is still training; only one run trains at a time.");
    expect(alert).toHaveTextContent("Wait for it to finish, or stop it, then try again.");
    expect(alert).toHaveTextContent("run_in_progress");
  });

  it("shows a plain error's message", () => {
    render(<ErrorState error={new Error("Something broke")} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Something broke");
  });

  it("offers a retry when given one", async () => {
    const retry = vi.fn();
    render(<ErrorState error={new Error("x")} retry={retry} />);
    expectEveryControlExplained();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
  });
});

describe("Empty", () => {
  it("shows its title, hint and action", () => {
    render(<Empty title="No datasets yet" hint="Make one from a folder of text." action={<button type="button">New dataset</button>} />);
    expect(screen.getByRole("heading", { name: "No datasets yet" })).toBeInTheDocument();
    expect(screen.getByText("Make one from a folder of text.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "New dataset" })).toBeInTheDocument();
  });
});

describe("Loading", () => {
  it("announces itself politely", () => {
    render(<Loading label="Loading runs" />);
    const status = screen.getByRole("status");
    expect(status).toHaveAttribute("aria-live", "polite");
    expect(status).toHaveTextContent("Loading runs");
  });
});
