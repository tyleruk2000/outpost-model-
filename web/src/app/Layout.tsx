/**
 * The frame around every screen: the header (the device the lab computes on, the
 * run training now and, while it trains, what the hardware is doing; the theme), the
 * navigation, and the screen itself.
 *
 * The layout also keeps queries fresh from the live event stream, so every screen
 * sees runs and tokenisers change without asking.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { Link, Outlet, useLocation, useMatch } from "react-router";
import { queriesToRefresh, useLiveConnection, useLiveEvents } from "../api/events";
import { activeRun, readOnlyRunsQuery, runsQuery, systemQuery } from "../api/queries";
import type { LabEvent, RunInfo } from "../api/types";
import { useAccessRequired } from "../api/accessSession";
import { LessonGuard } from "../features/follow/LessonGuard";
import { clearLesson, readLesson, subscribeLesson } from "../features/follow/session";
import { AccessPage } from "../features/access/AccessPage";
import { clearChatHandoff, readChatHandoffKey, revokeUnrelatedChatHandoff } from "../features/chat/chatHandoff";
import { ControlHelp, useExplained } from "../components/ControlHelp";
import { guideHref } from "../content/guideSlugs";
import { formatCount } from "../components/format";
import { HardwareMeter } from "./HardwareMeter";
import { JourneyStrip } from "../features/start/JourneyStrip";
import { currentNavItem, navGroups, navItems, stepNumber } from "./nav";
import { applyTheme, storedTheme, THEME_CHOICES, type ThemeChoice } from "./theme";
import "./Layout.css";
import { shortId } from "../components/recordNames";

/**
 * Refetched once the stream is back after a drop: what live events keep fresh, and
 * the system description, which fails while the server is down and is otherwise
 * never asked for again.
 */
const RESYNC_QUERY_KEYS = [["runs"], ["tokenisers"], ["system"], ["datasets"]];

/**
 * Keep the run list's step and latest losses current from `run.step` and `run.eval`
 * rows, refetch on changes that matter, and refetch everything live events cover
 * once the stream is back after a drop, since whatever happened meanwhile (a run
 * finishing, say) was never heard.
 */
function useLiveQueries(): void {
  const client = useQueryClient();
  useLiveEvents(
    (event: LabEvent) => {
      for (const { queryKey } of [runsQuery, readOnlyRunsQuery]) {
        if (event.type === "run.step") client.setQueryData<RunInfo[]>(queryKey, (runs) =>
          runs?.map((run) => (run.id === event.run_id ? { ...run, step: event.step } : run)),
        );
        if (event.type === "run.eval") client.setQueryData<RunInfo[]>(queryKey, (runs) =>
          runs?.map((run) =>
            run.id === event.run_id ? { ...run, last_train_loss: event.train_loss, last_val_loss: event.val_loss } : run,
          ),
        );
      }
      for (const filter of queriesToRefresh(event)) void client.invalidateQueries(filter);
    },
    {
      onResync: () => {
        for (const queryKey of RESYNC_QUERY_KEYS) void client.invalidateQueries({ queryKey });
      },
    },
  );
}

/** Says so while live updates are cut off; nothing while they flow. */
function LiveConnectionNotice() {
  const connection = useLiveConnection();
  return (
    <div role="status" aria-live="polite" className="live-notice">
      {connection === "reconnecting" ? (
        <span className="live-notice__text" title="Live updates stopped; the lab is trying to reach its server again">
          <span className="live-notice__dot" aria-hidden="true" />
          Reconnecting…
        </span>
      ) : null}
    </div>
  );
}

function DeviceBadge() {
  const system = useQuery(systemQuery);
  let value = "…";
  let title: string | undefined;
  if (system.isError) value = "not answering";
  if (system.data) {
    value = system.data.device;
    const threads = `${system.data.threads} CPU thread${system.data.threads === 1 ? "" : "s"}`;
    title = `PyTorch ${system.data.torch_version}; available: ${system.data.devices.join(", ")}; ${threads}`;
  }
  if (!system.data) return (
    <div className={`header-item${system.isError ? " header-item--error shell__warning" : ""}`} title={title}>
      <span className="header-item__label">{system.isError ? "Server" : "Device"}</span>
      <span className="header-item__value">{value}</span>
    </div>
  );
  // The words for each device follow the glossary's "Device" entry, which the badge opens.
  return (
    <Link className="header-item header-item--link" to={guideHref("docs/glossary.md", "device-device")} title={title}>
      <span className="header-item__label">Fastest device</span>{" "}
      <span className="header-item__value">{value}</span>
      <span className="visually-hidden">: {deviceSentence(value)} Opens the glossary entry.</span>
    </Link>
  );
}

const DEVICE_WORDS: Record<string, string> = {
  cpu: "the computer's main processor",
  mps: "a Mac's graphics processor",
  cuda: "an NVIDIA graphics card",
};

/**
 * What the badge's device means for a run: the server names the fastest device PyTorch
 * found (`config.py pick_device`), but a run set to Auto uses it only for a model of
 * 1,000,000 parameters or more and the CPU below that (`training/worker.py resolve_device`).
 */
export function deviceSentence(value: string): string {
  const words = DEVICE_WORDS[value] ?? value;
  if (value === "cpu") return `the fastest processor PyTorch found on this computer is ${words}, so every run uses it.`;
  return `the fastest processor PyTorch found on this computer, ${words}. A run set to Auto uses it for a model of 1,000,000 parameters or more and the CPU for a smaller one; each run says which it used.`;
}

const STATUS_LABELS: Record<string, string> = { running: "Running", paused: "Paused", queued: "Queued" };

function ActiveRun({ readOnly }: { readOnly: boolean }) {
  const runs = useQuery<RunInfo[]>(readOnly ? readOnlyRunsQuery : runsQuery);
  const run = activeRun(runs.data);
  if (runs.isError) {
    return (
      <div className="header-item header-item--error" title={runs.error.message}>
        <span className="header-item__value header-item__value--quiet">Cannot tell which run is training</span>
      </div>
    );
  }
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
      <span className="active-run__id">Run {shortId(run.id, "run")}</span>
      <span className="active-run__step">
        step {formatCount(run.step)} / {formatCount(run.total_steps)}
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
  const { control, help } = useExplained("app.layout.theme");
  return (
    <div className="theme-control">
    <div className="theme-switch" role="group" aria-label="Theme">
      {THEME_CHOICES.map((option) => (
        <button
          key={option}
          type="button"
          className="theme-switch__option"
          {...control}
          data-explain="app.layout.theme"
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
    <ControlHelp {...help} />
    </div>
  );
}

/** The widest a computer's name is drawn in the one-row header (`.machine-name`, AccessPage.css), in rem. */
const NAME_MAX_REM = 16;

/**
 * Whether the computer's name fits its room in the one-row header whole. A longer name is cut
 * short there with an ellipsis (the owner's decision of 29 December 2026), and the name can then
 * be reached by Tab: on focus or hover the whole name is drawn below it (Layout.css), and its
 * whole text is in the page for a screen reader. The name is measured on a hidden copy that is always drawn, in the header's own
 * typeface and text size, so it is measured again whenever either changes. The copy is drawn
 * from an attribute, not written in the page, so the name is in the page's text only once.
 */
function useNameFits(name: string | undefined) {
  const ruler = useRef<HTMLSpanElement>(null);
  const drawn = useRef<HTMLSpanElement>(null);
  const [fits, setFits] = useState(true);
  // Cut short as drawn: only then is the name a stop for Tab. Folded behind the Device button
  // (up to 75rem) it is hidden or shown whole, wrapped, and needs no stop of its own.
  const [cut, setCut] = useState(false);
  useLayoutEffect(() => {
    const copy = ruler.current;
    if (!copy) {
      setFits(true);
      setCut(false);
      return;
    }
    const measure = () => {
      const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
      // Its laid-out width: the copy is drawn shrunk to a point (Layout.css), which this ignores.
      setFits(copy.offsetWidth <= NAME_MAX_REM * rem + 1);
      const shown = drawn.current;
      setCut(Boolean(shown && shown.getClientRects().length > 0 && shown.scrollWidth > shown.clientWidth + 1));
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(copy);
    if (drawn.current) observer.observe(drawn.current);
    return () => observer.disconnect();
  }, [name]);
  return { ruler, drawn, fits, cut };
}

export function Layout() {
  const required = useAccessRequired();
  const { pathname, search } = useLocation();
  useLayoutEffect(() => {
    if (required) { clearChatHandoff(); clearLesson(); }
    else revokeUnrelatedChatHandoff(pathname, readChatHandoffKey(new URLSearchParams(search)));
  }, [pathname, search, required]);
  return required ? <AccessPage /> : <LabLayout />;
}

function LabLayout() {
  useLiveQueries();
  const system = useQuery(systemQuery);
  const lesson = useSyncExternalStore(subscribeLesson, readLesson);
  const { pathname, search } = useLocation();
  const current = currentNavItem(pathname);
  const ngram = useMatch("/ngram/:modelId?");
  const microscope = useMatch("/microscope");
  const chat = useMatch("/chat");
  const recordedExplore = useMatch("/explore");
  // A lesson page also tightens its own page header on a phone (courses.css); the shell header folds on every screen.
  const lessonScreen = useMatch("/courses/:courseId/:lessonId");
  const [menuOpen, setMenuOpen] = useState(false);
  // On a phone the computer and device fold behind one button (Layout.css), so each screen's
  // purpose and first action come first; on a wider screen the button is hidden.
  const [statusOpen, setStatusOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  const statusButton = useRef<HTMLButtonElement>(null);
  // Choosing a screen closes the phone's menu and its Device fold, so the new screen is what shows.
  useLayoutEffect(() => {
    setMenuOpen(false);
    setStatusOpen(false);
  }, [pathname]);
  // Escape shuts the fold from the button as from inside it, and focus is left on the button.
  const closeStatus = (event: KeyboardEvent) => {
    if (event.key !== "Escape" || !statusOpen) return;
    setStatusOpen(false);
    statusButton.current?.focus();
  };
  const name = useNameFits(system.data?.machine);
  const readOnly = ngram !== null || microscope !== null || ((chat !== null || recordedExplore !== null) && new URLSearchParams(search).has("reply"));
  return (
    // The frame is what the shell's layouts are chosen by (Layout.css): its width in the page's
    // own text size, so a wide window with large text gets the layout of the width it holds in
    // that text (lab-tmd).
    <div className="shell-frame">
    <div className="shell" data-compact-header={lessonScreen ? "true" : undefined}>
      <a className="skip-link" href="#main">
        Skip to the screen
      </a>
      <header className="shell__header" data-name-cut={name.fits ? undefined : "true"}>
        <Link className="brand" to="/">
          Model lab
        </Link>
        {/* One short word keeps the lab's name, this button and the theme switch on one row at 390 px;
            the name says all it unfolds. */}
        <button ref={statusButton} type="button" className="shell__status-toggle" aria-expanded={statusOpen} aria-controls="shell-status"
          aria-label="Computer and device" onClick={() => setStatusOpen(open => !open)} onKeyDown={closeStatus}>Device</button>
        <div className="shell__status" id="shell-status" data-open={statusOpen ? "true" : "false"} onKeyDown={closeStatus}>
          {/* What the Device button folds: the computer and the device, and the hardware meter.
              It draws nothing of its own (Layout.css): its parts stand in the row as before, the
              meter last. Only when the shell is 48rem to 59rem wide in the reader's own text size
              (769 to 944 px at the usual size, 1024 px at 125%, or 1440 px at 175%, say) does it
              become one panel, opened over the page, so the run's readout keeps its room (lab-97v,
              lab-tmd). */}
          <div className="shell__fold">
            {/* The computer and the device, one above the other; up to 75rem of the reader's text
                (1200 px at the usual size) they fold behind the Device button and open over the
                page (Layout.css), so the run's readout keeps its room. Wider, a name too long for
                its room is cut short in the row, and whole on focus or hover. */}
            <div className="shell__machine">
              {system.data?.machine && <span className="header-item" title="The name of the computer this lab runs on">
                <span className="header-item__label">Computer</span>
                <span ref={name.drawn} className="machine-name"
                  title={name.fits || !name.cut ? system.data.machine : undefined}
                  data-name={name.fits ? undefined : system.data.machine}
                  tabIndex={!name.fits && name.cut ? 0 : undefined}>{system.data.machine}</span>
              </span>}
              <DeviceBadge />
            </div>
            <HardwareMeter readOnly={readOnly} />
          </div>
          {system.data?.network && <span className="header-item__label shell__warning">Network mode</span>}
          <LiveConnectionNotice />
          <ActiveRun readOnly={readOnly} />
        </div>
        <ThemeSwitch />
        {system.data?.machine && <span className="machine-name__ruler" aria-hidden="true"><span ref={name.ruler} data-name={system.data.machine} /></span>}
      </header>
      <nav className="shell__nav" aria-label="Main">
        {/* On a phone the menu would fill the first screen, so it folds behind this
            button; on a wider screen the button is hidden and the menu always shows. */}
        <button
          ref={menuButton}
          type="button"
          className="shell__menu-toggle"
          aria-expanded={menuOpen}
          aria-controls="shell-menu"
          onClick={() => setMenuOpen(open => !open)}
        >
          <span className="shell__menu-word">Menu</span>
          <span className="shell__menu-current" aria-hidden="true" data-section-accent={current?.accent ?? "utility"} data-current={current?.label ?? ""} />
        </button>
        <div
          id="shell-menu"
          className="shell__menu"
          data-open={menuOpen ? "true" : "false"}
          onKeyDown={event => {
            if (event.key !== "Escape" || !menuOpen) return;
            setMenuOpen(false);
            menuButton.current?.focus();
          }}
        >
        <div className="nav-groups">
        {navGroups.map(group => {
          const items = navItems.filter(item => item.group === group.id);
          const List = group.id === "make" ? "ol" : "ul";
          return <div key={group.id} className="nav-group">
            <p className="nav-group__title" id={`nav-group-${group.id}`}>{group.title}</p>
            {group.id === "make" && <p className="shell__nav-caption">Numbered: the six steps of making and using a model, in order.</p>}
            <List className="nav-list" aria-labelledby={`nav-group-${group.id}`}>
              {items.map(item => {
                const number = stepNumber(item);
                return <li key={item.path}>
                  <Link
                    className="nav-link"
                    to={item.path}
                    data-section-accent={item.accent ?? "utility"}
                    aria-current={item === current ? "page" : undefined}
                  >
                    {number !== undefined && <span className="nav-link__number" aria-hidden="true">{number}</span>}
                    {item.label}
                  </Link>
                </li>;
              })}
            </List>
          </div>;
        })}
        </div>
        {system.data ? (
          <p className="shell__data-dir" title="Where the lab keeps its local files">
            <span className="shell__data-label">Data folder</span>
            <span className="shell__data-path">{system.data.data_dir}</span>
          </p>
        ) : null}
        </div>
      </nav>
      <main className="shell__main" id="main" tabIndex={-1} data-section-accent={current?.accent ?? "utility"}>
        <LessonGuard />
        <JourneyStrip />
        {lesson && pathname !== "/learn/follow" && <p className="section__note"><Link to="/learn/follow">Return to your connected example</Link> · Its temporary lesson keeps the same saved model and inputs.</p>}
        <Outlet />
      </main>
    </div>
    </div>
  );
}
