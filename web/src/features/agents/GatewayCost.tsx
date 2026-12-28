/**
 * Cost, shown honestly: what Ollama reported spending (measured), what the cache's hits did
 * not spend (estimated from each hit's own first miss), and money only from a price the
 * person types with its currency and the date they read it (not after today). The price is kept in this tab's memory only and
 * never saved or sent (the design's decision 7); the lab ships no price.
 *
 * The figures are worked out in gatewayMeasures.ts from the whole log as kept, read 200
 * lines at a time (files only); one experiment's figures are its own lines'.
 */
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatCount, formatDuration } from "../../components/format";
import { type GatewayOverview, type LogLine, useGatewayExperiments, useWholeLog } from "./gatewayApi";
import { localToday, MAX_CURRENCY, money, notSpentByHits, type Price, priceProblem, spentOver } from "./gatewayMeasures";
import { EXPERIMENT_WORDS } from "./gatewayWords";

const ALL = "", OUTSIDE = "outside";
const seconds = (nanoseconds: number) => formatDuration(nanoseconds, "ns", { as: "s", digits: 2 });

export function GatewayCost({ gateway }: { gateway: GatewayOverview }) {
  const log = useWholeLog(gateway.limits.log_lines);
  const experiments = useGatewayExperiments();
  const [scope, setScope] = useState(ALL);
  const [price, setPrice] = useState<Price>({ input: "", output: "", currency: "", date: "" });
  // Read on every draw, so a tab left open past midnight takes the new day.
  const today = localToday();
  const problem = priceProblem(price, today);
  const ready = problem == null;
  const amount = (value: number | null) => value == null ? problem : value.toLocaleString("en-GB", { maximumSignificantDigits: 4 });
  const all = log.data?.lines ?? [];
  const ids = [...new Set(all.map(l => l.experiment).filter((id): id is string => !!id))].reverse();
  const named = new Map((experiments.data?.experiments ?? []).map(e => [e.id, EXPERIMENT_WORDS[e.kind]]));
  const chosen = scope && scope !== OUTSIDE && !ids.includes(scope) ? ALL : scope;
  const lines: LogLine[] = chosen === ALL ? all : chosen === OUTSIDE ? all.filter(l => !l.experiment) : all.filter(l => l.experiment === chosen);
  const spent = spentOver(lines);
  const saved = notSpentByHits(lines, all);
  const field = (name: keyof Price) => (event: { target: { value: string } }) => setPrice(old => ({ ...old, [name]: event.target.value }));

  return <div className="ag-stack">
    <p>Ollama on this computer charges nothing per request. What a request costs here is the computer’s time; what it would cost on a hosted model is
      its <GlossaryTerm term="Token">tokens</GlossaryTerm> times that provider’s price (<GlossaryTerm term="Token pricing">token pricing</GlossaryTerm>). So the table below has three kinds of
      figure, each labelled: <strong>measured</strong>, what Ollama reported spending; <strong>estimated</strong>, what the cache’s hits did not spend;
      and <strong>your figure</strong>, money from a price you type. The lab ships no price.</p>
    <div className="ag-fields">
      <Explained id="agents.gateway.cost_scope">
        {control => <label className="field"><span className="field__label">Which requests</span>
          <select {...control} value={chosen} onChange={event => setScope(event.target.value)} disabled={!all.length}>
            <option value={ALL}>The whole log</option>
            <option value={OUTSIDE}>Requests not sent by an experiment</option>
            {ids.map(id => <option key={id} value={id}>{named.get(id) ?? "An experiment whose record is no longer kept"}, {id}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.price_input">
        {control => <label className="field"><span className="field__label">Price per million tokens read</span>
          <input {...control} type="number" min={0} step="any" inputMode="decimal" value={price.input} onChange={field("input")} /></label>}
      </Explained>
      <Explained id="agents.gateway.price_output">
        {control => <label className="field"><span className="field__label">Price per million tokens written</span>
          <input {...control} type="number" min={0} step="any" inputMode="decimal" value={price.output} onChange={field("output")} /></label>}
      </Explained>
      <Explained id="agents.gateway.price_currency">
        {control => <label className="field"><span className="field__label">Currency of the prices</span>
          <input {...control} type="text" maxLength={MAX_CURRENCY} autoComplete="off" spellCheck={false} value={price.currency}
            onChange={field("currency")} placeholder="as the price list writes it" /></label>}
      </Explained>
      <Explained id="agents.gateway.price_date">
        {control => <label className="field"><span className="field__label">The date you read the prices</span>
          <input {...control} type="date" max={today} value={price.date} onChange={field("date")} /></label>}
      </Explained>
    </div>
    <p className="ag-note">The money is in the currency you name, as your price list gives it: the lab converts nothing. The prices are kept in this
      tab only: they are not saved and not sent anywhere, and a reload forgets them.</p>
    {log.isPending ? <Loading label="Reading the whole request log" />
      : log.isError ? <ErrorState error={log.error} retry={() => void log.refetch()} />
        : !all.length ? <Empty title="No requests yet: nothing has been spent" hint="Send one request or start an experiment above; its tokens and model time are added up here." />
          : <>
            <TableScroll label="What the requests cost">
              <table className="data-table teaching-table ag-table ag-gw-wide">
                <caption>What {chosen === ALL ? "every request in the log" : chosen === OUTSIDE ? "the requests not sent by an experiment" : `experiment ${chosen}’s requests`} cost
                  ({formatCount(spent.requests)} {spent.requests === 1 ? "request" : "requests"})</caption>
                <thead><tr><th scope="col">Figure</th><th scope="col">Tokens read</th><th scope="col">Tokens written</th><th scope="col">Model time (Ollama’s total)</th>
                  <th scope="col">Money (your figure{ready ? `, in ${price.currency.trim()}, prices read ${price.date}` : ""})</th></tr></thead>
                <tbody>
                  <tr><th scope="row">Spent (measured: Ollama’s counts over {formatCount(spent.reported)} {spent.reported === 1 ? "attempt" : "attempts"})</th>
                    <td className="data-table__num">{formatCount(spent.promptTokens)}</td><td className="data-table__num">{formatCount(spent.outputTokens)}</td>
                    <td className="data-table__num">{seconds(spent.modelNs)}</td><td>{amount(money(spent.promptTokens, spent.outputTokens, price, today))}</td></tr>
                  <tr><th scope="row">Not spent by {formatCount(saved.matched)} {saved.matched === 1 ? "hit" : "hits"} (estimated)</th>
                    <td className="data-table__num">{formatCount(saved.promptTokens)}</td><td className="data-table__num">{formatCount(saved.outputTokens)}</td>
                    <td className="data-table__num">{seconds(saved.modelNs)}</td><td>{amount(money(saved.promptTokens, saved.outputTokens, price, today))}</td></tr>
                </tbody>
              </table>
            </TableScroll>
            <ul className="ag-list ag-note">
              <li>Spent adds up every attempt that reached Ollama, failed ones included when they reported counts.{spent.notReported > 0 &&
                ` ${formatCount(spent.notReported)} ${spent.notReported === 1 ? "attempt" : "attempts"} reported no counts (one that ended at a time limit, or failed before Ollama finished): their tokens are not known and are not in these sums.`}</li>
              <li>Not spent is estimated: each hit is costed as the miss that kept its reply, which assumes a repeat would have cost what the first did.
                {saved.unmatched > 0 && ` ${formatCount(saved.unmatched)} ${saved.unmatched === 1 ? "hit is" : "hits are"} left out: the miss that kept the reply is no longer in the log, or reported no counts.`}
                {saved.hits === 0 && " There is no hit among these requests."}</li>
              <li>The estimate leaves out a hosted provider’s own discounts for repeated prompts, what running the gateway itself costs, and that a fallback model
                may have another price: type that model’s prices to see its figure.</li>
              {!log.data.complete && <li>The log could not be read to its end in {formatCount(Math.ceil(gateway.limits.log_lines / 200) + 1)} reads, so the oldest requests are not counted.</li>}
            </ul>
          </>}
  </div>;
}
