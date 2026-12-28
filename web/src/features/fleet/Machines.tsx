/**
 * Machines: the other labs this lab, the control lab, can check on (design:
 * `docs/superpowers/specs/2026-12-20-fleet-of-machines-design.md`, task 10 of its plan).
 *
 * The list is read from this lab's own files (`GET /api/fleet/machines`). A machine is
 * asked when the person adds it (`AddMachine`) or presses its Check (`MachineCard`), and,
 * as the design says, when the screen is opened and every 10 seconds while it stays open
 * and in view (`autoCheck.ts`, which holds every bound); the screen says so. Runs are sent
 * from a GPT run's page (`SendRun.tsx`), and the screen says so.
 *
 * States: loading, the list's failure (with the chmod step for an unsafe record), empty
 * (what a fleet is for, the diagram, the command that turns fleet access on, and Add a
 * machine), and the list. Keyboard: Add a machine opens the form with focus on Name and
 * Cancel returns it; a machine added takes focus on its card; a machine removed is
 * announced by a line that takes focus.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { systemQuery } from "../../api/queries";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { Empty, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { AddMachine } from "./AddMachine";
import { machinesQuery, type MachineView } from "./api";
import { AUTOMATIC_AT_ONCE, createLimiter } from "./autoCheck";
import { FleetDiagram } from "./FleetDiagram";
import { stateWords } from "./fleetWords";
import { MachineCard } from "./MachineCard";
import "./fleet.css";

const START = 'MODELLAB_NETWORK=1 MODELLAB_ROOTS="$HOME/lab-texts" MODELLAB_FLEET_PEER=1 scripts/start.sh';
const NETWORK_GUIDE = guideHref("docs/running-on-another-machine.md");
const TUNNEL_GUIDE = guideHref("docs/running-on-another-machine.md", "use-an-ssh-tunnel");
const FLEET_GUIDE = guideHref("docs/concepts/a-fleet-of-machines.md");

function TurnOnFleetAccess() {
  return <>
    <ol className="fleet-steps">
      <li>
        In the lab's folder on that computer, start the lab in network mode with <GlossaryTerm term="Fleet access">fleet
        access</GlossaryTerm> on. Network mode needs a folder to share; see <Link to={NETWORK_GUIDE}>running on another
        machine</Link>.
        <pre className="fleet-command"><code>{START}</code></pre>
      </li>
      <li>
        Its terminal lists the addresses it answers on, and says where its <GlossaryTerm term="Fleet key">fleet key</GlossaryTerm> is
        and the command that reads it, for example <code>cat /home/me/modellab/data/fleet-key</code>. The key itself is never
        printed. Run that command on that computer to see the key: 64 characters, 0 to 9 and a to f. Anyone with it can make
        that machine train, so copy it only into this lab.
      </li>
      <li>
        Here, choose Add a machine and give a name, its address (http://, an address from that list, a colon and the port,
        for example http://192.168.1.20:8321) and the key.
      </li>
    </ol>
    <p>
      Without network mode, <code>MODELLAB_FLEET_PEER=1 scripts/start.sh</code> on that computer answers only there.
      Reach it through an <Link to={TUNNEL_GUIDE}>SSH tunnel</Link> from this computer
      (<code>ssh -N -L 127.0.0.1:18421:127.0.0.1:8321 you@that-computer</code>) and add http://127.0.0.1:18421. The tunnel
      also encrypts the traffic.
    </p>
  </>;
}

function HowItIsProtected() {
  return (
    <details className="fleet-details">
      <summary>How a check is protected</summary>
      <p>
        Each request carries this lab's identity, the time and a <GlossaryTerm term="Nonce">nonce</GlossaryTerm>, a random
        number used once, with a <GlossaryTerm term="Message signature">message signature</GlossaryTerm> over all of them
        made with the fleet key. The machine refuses a time more than 300 seconds from its own clock (the screen then
        shows the <GlossaryTerm term="Clock difference">clock difference</GlossaryTerm>) and a nonce it has accepted in
        the last 660 seconds, so a recorded request cannot be sent again while the machine keeps running:
        a <GlossaryTerm term="Replay attack">replay</GlossaryTerm>.
        Its answer is signed too, and this lab checks that it came from the <GlossaryTerm term="Machine identity">machine
        identity</GlossaryTerm> it pinned when the machine was added. Every request after the add also names that
        identity, so another machine that holds the same key refuses it. Two labs work together only when their <GlossaryTerm
        term="Fleet protocol version">fleet protocol version</GlossaryTerm> is the same; their <GlossaryTerm
        term="Lab version">lab version</GlossaryTerm> may differ.
      </p>
    </details>
  );
}

function ListFailure({ error, dataDir, retry }: { error: unknown; dataDir: string | null; retry: () => void }) {
  const words = stateWords(error instanceof ApiError ? error.code : "server_unreachable", error instanceof ApiError ? error.fields : {}, {
    dataDir, serverWords: error instanceof Error ? { message: error.message, hint: error instanceof ApiError ? error.hint : null } : undefined,
  });
  return (
    <div className="state state--error" role="alert">
      <p className="state__message">{words.what}</p>
      {words.next ? <p className="state__hint">{words.next}</p> : null}
      {words.command ? <p><code>{words.command}</code></p> : null}
      <div className="state__footer">
        <Explained action="components.error.retry">
          {control => <button type="button" className="button button--small" {...control} onClick={retry}>Try again</button>}
        </Explained>
      </div>
    </div>
  );
}

export function Machines() {
  const client = useQueryClient();
  const list = useQuery(machinesQuery);
  const system = useQuery(systemQuery);
  const [adding, setAdding] = useState(false);
  const [added, setAdded] = useState<string | null>(null);
  const [removed, setRemoved] = useState<{ words: string; key: number } | null>(null);
  const [focusOn, setFocusOn] = useState<string | null>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const removedLine = useRef<HTMLParagraphElement>(null);
  const headings = useRef(new Map<string, HTMLHeadingElement>());
  const [limiter] = useState(() => createLimiter(AUTOMATIC_AT_ONCE));
  const dataDir = system.data?.data_dir ?? null;
  const labVersion = typeof system.data?.version === "string" ? system.data.version : null;
  const machines = list.data ?? [];

  // A machine just added takes focus on its card, once the card is drawn.
  useEffect(() => {
    if (!focusOn) return;
    const heading = headings.current.get(focusOn);
    if (heading) {
      heading.focus();
      setFocusOn(null);
    }
  }, [focusOn, machines]);
  useLayoutEffect(() => { if (removed) removedLine.current?.focus(); }, [removed]);

  const onAdded = useCallback((machine: MachineView) => {
    setAdding(false);
    setRemoved(null);
    setAdded(`Added ${machine.name}. Its key's short id is ${machine.short_key_id ?? "not known"}: it should match the “Fleet key short id” line in the machine's terminal.`);
    client.setQueryData<MachineView[]>(machinesQuery.queryKey, current =>
      current?.some(item => item.machine === machine.machine) ? current : [...(current ?? []), machine]);
    setFocusOn(machine.machine);
    void client.invalidateQueries({ queryKey: machinesQuery.queryKey });
  }, [client]);
  const onClose = useCallback(() => {
    setAdding(false);
    // The opener is drawn again in this commit; focus it after.
    requestAnimationFrame(() => opener.current?.focus());
  }, []);
  const onRemoved = useCallback((name: string) => {
    setAdded(null);
    setRemoved(previous => ({ words: `Removed ${name}. Nothing on the machine changed.`, key: (previous?.key ?? 0) + 1 }));
    void client.invalidateQueries({ queryKey: machinesQuery.queryKey });
  }, [client]);

  const addOpener = (
    <button ref={opener} type="button" className={adding ? "button" : "button button--primary"} aria-expanded={adding}
      aria-controls="fleet-add" onClick={() => setAdding(true)}>Add a machine</button>
  );
  const addForm = adding ? <div id="fleet-add"><AddMachine onAdded={onAdded} onClose={onClose} /></div> : null;
  const announcements = <>
    <p className="fleet-announcement" role="status">{added}</p>
    {removed ? <p key={removed.key} className="fleet-announcement" role="status" tabIndex={-1} ref={removedLine}>{removed.words}</p> : null}
  </>;

  let body;
  if (list.isPending) {
    body = <Loading label="Loading machines" />;
  } else if (list.isError) {
    body = <ListFailure error={list.error} dataDir={dataDir} retry={() => { void list.refetch(); }} />;
  } else if (machines.length === 0) {
    body = <>
      <section className="fleet-intro" aria-labelledby="fleet-purpose">
        <h2 id="fleet-purpose">What a fleet is for</h2>
        <p>
          A <GlossaryTerm term="Fleet">fleet</GlossaryTerm> is several computers that each run Model lab, used from one of
          them: this lab, the <GlossaryTerm term="Control lab">control lab</GlossaryTerm>. Someone with a laptop and a desktop
          with a graphics card, or a class with a few mixed computers, adds each other computer here as a machine and sees
          what it is and what it is doing.
        </p>
        <p>
          Here you can add a machine, check it and remove it. Once it is added, you can send a GPT run's settings from its page
          for the machine to train, and follow the run from Runs. The guide <Link to={FLEET_GUIDE}>A fleet of
          machines</Link> sends one run to a second lab step by step, with what crossed and what was measured.
        </p>
        <FleetDiagram />
      </section>
      <section className="fleet-intro" aria-labelledby="fleet-turn-on">
        <h2 id="fleet-turn-on">Turn on fleet access on the other computer</h2>
        <TurnOnFleetAccess />
      </section>
      <Empty title="No machines yet" hint="Once fleet access is on there, add the machine by its address and key." action={addOpener} />
      {addForm}
      <HowItIsProtected />
    </>;
  } else {
    body = <>
      <p className="fleet-lede">
        Each machine is another computer running Model lab with <GlossaryTerm term="Fleet access">fleet access</GlossaryTerm> on,
        added here with its <GlossaryTerm term="Fleet key">fleet key</GlossaryTerm>. This lab, the <GlossaryTerm
        term="Control lab">control lab</GlossaryTerm>, asks each machine what it is and what it is doing. To have a machine train, send a GPT
        run's settings from its page; runs sent are listed on Runs, under Sent to other machines. The guide <Link
        to={FLEET_GUIDE}>A fleet of machines</Link> walks through one run sent and compared.
      </p>
      <p className="fleet-lede">
        It checks each machine when you open this screen, then every 10 seconds while the screen is open and in view, and
        when you press Check. It asks nothing while the page is hidden or you leave this screen. A machine that fails three
        checks in a row is asked once a minute; one whose key was refused is asked again only when you press Check or open this screen again. Once a
        different identity answers at a machine's address, found by a check or by following a run, nothing more is sent
        there until you remove the machine and add it again.
      </p>
      <div className="fleet-toolbar">{addOpener}</div>
      {addForm}
      <ul className="fleet-list" aria-label="Machines">
        {machines.map(machine => (
          <li key={machine.machine}>
            <MachineCard machine={machine} labVersion={labVersion} dataDir={dataDir} onRemoved={onRemoved} limiter={limiter}
              ref={element => {
                if (element) headings.current.set(machine.machine, element);
                else headings.current.delete(machine.machine);
              }} />
          </li>
        ))}
      </ul>
      <details className="fleet-details">
        <summary>Turn on fleet access on the other computer</summary>
        <TurnOnFleetAccess />
      </details>
      <FleetDiagram />
      <HowItIsProtected />
    </>;
  }

  return (
    <Page title="Machines" lede="Other computers running Model lab that this lab can check on.">
      {/* In one place for every state, so removing the last machine does not draw the
          line again (and lose its focus) when the screen turns to its empty state. */}
      {list.isPending || list.isError ? null : announcements}
      {body}
    </Page>
  );
}
