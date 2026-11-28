/**
 * The frame around every screen: the header (the device the lab computes on, the
 * run training now, the theme), the navigation, and the screen itself.
 *
 * The layout also keeps queries fresh from the live event stream, so every screen
 * sees runs and tokenisers change without asking.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, NavLink, Outlet } from "react-router";
import { queryKeyToRefresh, useLiveEvents } from "../api/events";
import { activeRun, runsQuery, systemQuery } from "../api/queries";
import type { LabEvent, RunInfo } from "../api/types";
import { navItems } from "./nav";
import { applyTheme, storedTheme, THEME_CHOICES, type ThemeChoice } from "./theme";
import "./Layout.css";

/** Keep the run list's step current from `run.step` rows, and refetch on changes that matter. */
function useLiveQueries(): void {
  const client = useQueryClient();
  useLiveEvents((event: LabEvent) => {
    if (event.type === "run.step") {
      client.setQueryData<RunInfo[]>(runsQuery.queryKey, (runs) =>
        runs?.map((run) => (run.id === event.run_id ? { ...run, step: event.step } : run)),
      );
    }
    const key = queryKeyToRefresh(event);
    if (key) void client.invalidateQueries({ queryKey: key });
  });
}

function DeviceBadge() {
  const system = useQuery(systemQuery);
  let value = "…";
  let title: string | undefined;
  if (system.isError) value = "not answering";
  if (system.data) {
    value = system.data.device;
    title = `PyTorch ${system.data.torch_version}; available: ${system.data.devices.join(", ")}`;
  }
  return (
    <div className={`header-item${system.isError ? " header-item--error" : ""}`} title={title}>
      <span className="header-item__label">{system.isError ? "Server" : "Device"}</span>
      <span className="header-item__value">{value}</span>
    </div>
  );
}

const STATUS_LABELS: Record<string, string> = { running: "Running", paused: "Paused", queued: "Starting" };

function ActiveRun() {
  const runs = useQuery(runsQuery);
  const run = activeRun(runs.data);
  if (!run) {
    return (
      <div className="header-item">
        <span className="header-item__value header-item__value--quiet">{runs.isPending ? "…" : "No run training"}</span>
      </div>
    );
  }
  const fraction = run.total_steps > 0 ? Math.min(1, run.step / run.total_steps) : 0;
  return (
    <Link className={`active-run active-run--${run.status}`} to={`/runs/${run.id}`}>
      <span className="active-run__status">
        <span className="active-run__dot" aria-hidden="true" />
        {STATUS_LABELS[run.status] ?? run.status}
      </span>
      <span className="active-run__id">Run {run.id.slice(0, 6)}</span>
      <span className="active-run__step">
        step {run.step} / {run.total_steps}
      </span>
      <span className="active-run__bar" aria-hidden="true">
        <span className="active-run__fill" style={{ inlineSize: `${fraction * 100}%` }} />
      </span>
    </Link>
  );
}

const THEME_LABELS: Record<ThemeChoice, string> = { system: "Auto", light: "Light", dark: "Dark" };

function ThemeSwitch() {
  const [choice, setChoice] = useState<ThemeChoice>(storedTheme);
  return (
    <div className="theme-switch" role="group" aria-label="Theme">
      {THEME_CHOICES.map((option) => (
        <button
          key={option}
          type="button"
          className="theme-switch__option"
          aria-pressed={choice === option}
          title={option === "system" ? "Follow the system setting" : undefined}
          onClick={() => {
            applyTheme(option);
            setChoice(option);
          }}
        >
          {THEME_LABELS[option]}
        </button>
      ))}
    </div>
  );
}

export function Layout() {
  useLiveQueries();
  const system = useQuery(systemQuery);
  return (
    <div className="shell">
      <a className="skip-link" href="#main">
        Skip to the screen
      </a>
      <header className="shell__header">
        <Link className="brand" to="/">
          Model lab
        </Link>
        <div className="shell__status">
          <ActiveRun />
          <DeviceBadge />
        </div>
        <ThemeSwitch />
      </header>
      <nav className="shell__nav" aria-label="Main">
        <ol className="nav-list">
          {navItems.map((item, index) => (
            <li key={item.path}>
              <NavLink className="nav-link" to={item.path}>
                <span className="nav-link__number" aria-hidden="true">
                  {index + 1}
                </span>
                {item.label}
              </NavLink>
            </li>
          ))}
        </ol>
        {system.data ? (
          <p className="shell__data-dir" title="Every dataset, tokeniser and run is kept here">
            <span className="shell__data-label">Data folder</span>
            <span className="shell__data-path">{system.data.data_dir}</span>
          </p>
        ) : null}
      </nav>
      <main className="shell__main" id="main" tabIndex={-1}>
        <Outlet />
      </main>
    </div>
  );
}
