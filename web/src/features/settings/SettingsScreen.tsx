import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useId, useRef, useState } from "react";
import { Link } from "react-router";
import { systemQuery } from "../../api/queries";
import { api } from "../../api/client";
import type { ChatApiCompletion, ChatApiModels, LabSettings, PrivateModelWarning } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { Explained } from "../../components/ControlHelp";
import { usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { requireAccess } from "../../api/accessSession";
import { guideForSettings, guideHref } from "../../content/guideSlugs";
import { McpServerCard } from "./McpServerCard";
import { ResetData } from "./ResetData";
import "./settings.css";

const settingsKey = ["settings"] as const;
const testTokenLimit = 32;

function TryMessage({ model, warning, completionPath }: { model?: string; warning?: PrivateModelWarning; completionPath: string }) {
  const consent = usePrivateModelConsent(model, warning);
  const [message, setMessage] = useState("The rain fell on");
  const sending = useRef(false);
  const testEffect = useId();
  const reply = useMutation({
    // Consent applies when Send test message is pressed. Never queue it for a reconnect.
    networkMode: "always",
    retry: false,
    mutationFn: (sent: { model: string; message: string; confirmed: boolean }) => api.post<ChatApiCompletion>(completionPath, {
      model: sent.model,
      ...(sent.confirmed ? { confirm_private: true } : {}),
      messages: [{ role: "user", content: sent.message }],
      stream: false,
      max_tokens: testTokenLimit,
    }),
    onSettled: () => { sending.current = false; },
  });
  return (
    <>
      {model && <form className="section" onSubmit={(event) => {
        event.preventDefault();
        if (consent.blocked || !message.trim() || reply.isPending || sending.current) return;
        sending.current = true;
        reply.mutate({ model, message, confirmed: consent.confirmed });
      }}>
        <Explained id="settings.test.message">
          {control => <label className="field">
            <span className="field__label">Message</span>
            <textarea {...control} className="field__input" rows={2} value={message} onChange={(event) => setMessage(event.target.value)} />
          </label>}
        </Explained>
        <ul id={testEffect} className="section__note">
          <li>Send one message to <code>{model}</code> through the lab’s chat API.</li>
          <li>This short connection test requests up to {testTokenLimit} new tokens. The reply may stop sooner. The model’s weights stay fixed.</li>
        </ul>
        {consent.notice}
        <Explained action="settings.test.send">
          {control => <div><button type="submit" className="button button--primary" {...control} aria-describedby={`${testEffect} ${control["aria-describedby"]}`}
            disabled={consent.blocked || !message.trim()} aria-disabled={reply.isPending || undefined}>Send test message</button></div>}
        </Explained>
        <p className="section__note"><Link to="/chat">Open Chat</Link> for a normal conversation.</p>
      </form>}
      {reply.isPending && <Loading label={`Waiting for the reply from ${reply.variables.model}`} />}
      {reply.isError && <>
        <p>Request to {reply.variables.model} failed.</p>
        <ErrorState error={reply.error} />
      </>}
      <div aria-live="polite">
        {reply.isSuccess && <>
          <h3 className="section__title">Reply from {reply.data.model}</h3>
          {message !== reply.variables.message && <p>In reply to “{reply.variables.message}”</p>}
          <p className="settings-reply">{reply.data.choices[0].message.content || "The model returned an empty line."}</p>
          <p className="section__note">The reply uses the model name sent with that request. The response gives the text produced, with no exact saved step in this view.</p>
        </>}
      </div>
    </>
  );
}

function AvailableModels({ network }: { network: boolean }) {
  const [selected, setSelected] = useState("");
  const models = useQuery({
    queryKey: [...settingsKey, "models", network],
    queryFn: ({ signal }) => api.get<ChatApiModels>(network ? "/api/settings/chat/models" : "/v1/models", { signal }),
  });
  const names = models.data?.data.map((model) => model.id) ?? [];
  const current = names.includes(selected) ? selected : names[0];
  return (
    <section className="section settings-card" aria-labelledby="settings-models">
      <div className="section__header">
        <h2 className="section__title" id="settings-models">Available models</h2>
        <Explained action="settings.models.refresh">
          {control => <button className="button button--small" type="button" {...control} aria-disabled={models.isFetching || undefined} onClick={() => {
            if (!models.isFetching) void models.refetch({ cancelRefetch: false });
          }}>Refresh model names</button>}
        </Explained>
      </div>
      {models.isFetching && <Loading label="Loading model names" />}
      {models.isError && <ErrorState error={models.error} />}
      {models.data && !current && (
        <Empty title="No models yet" hint="A run appears here once a model that can write text has saved a checkpoint or snapshot."
          action={<Link to="/train">Train a model</Link>} />
      )}
      {current && (
        <Explained id="settings.models.model">
        {control => <div className="field">
          <div className="context-help-row">
            <label className="field__label" htmlFor="settings-model-name">Model</label>
            <ContextHelp term="model names">
              <p>A name such as <code>lab-&lt;run id&gt;</code> follows that run’s latest saved step. The same name can use newer weights after the run saves again.</p>
              <p>Other programs send <code>role</code> and <code>content</code> for each message to the compatible API. The lab’s own Chat uses <code>/api/chat</code> with a different message format and an explicit saved step.</p>
              <Link to={guideHref("docs/chat-and-generation.md", "try-the-compatible-api-in-a-terminal")}>Try the compatible API in a terminal</Link>
            </ContextHelp>
          </div>
          <select {...control} id="settings-model-name" className="field__input field__input--mono" value={current} onChange={(event) => setSelected(event.target.value)}>
            {names.map((name) => <option value={name} key={name}>{name}</option>)}
          </select>
          <p className="section__note">The server lists these names for other programs to call. A lab model name uses the latest eligible save when the request starts. A new save can change which weights it opens.</p>
        </div>}
        </Explained>
      )}
      <TryMessage completionPath={network ? "/api/settings/chat/completions" : "/v1/chat/completions"} model={current} warning={models.data?.data.find(model => model.id === current)?.privacy_warning} />
    </section>
  );
}

function SignOut() {
  const queries = useQueryClient();
  const leave = useMutation({
    networkMode: "always",
    retry: false,
    mutationFn: () => api.post<{ signed_in: boolean }>("/api/access/sign-out", {}),
    onSuccess: async () => {
      await queries.cancelQueries();
      queries.clear();
      requireAccess(true);
    },
  });
  return (
    <section className="section settings-card" aria-labelledby="settings-sign-out">
      <h2 id="settings-sign-out" className="section__title">This browser</h2>
      <p>This browser opened the lab with the access token. Its sign-in lasts until the browser ends its session.</p>
      <Explained action="settings.access.sign_out">
        {control => <div><button type="button" className="button" {...control} aria-disabled={leave.isPending || undefined}
          onClick={() => { if (!leave.isPending) leave.mutate(); }}>Sign out of this browser</button></div>}
      </Explained>
      {leave.isPending && <Loading label="Signing out" />}
      {leave.isError && <ErrorState error={leave.error} />}
    </section>
  );
}

export function SettingsScreen() {
  const client = useQueryClient();
  const settings = useQuery({
    queryKey: settingsKey,
    queryFn: ({ signal }) => api.get<LabSettings>("/api/settings", { signal }),
  });
  const change = useMutation({
    mutationFn: (enabled: boolean) => api.put<LabSettings>("/api/settings", { openai_api: enabled }),
    onSuccess: (saved) => client.setQueryData(settingsKey, saved),
  });
  const system = useQuery(systemQuery);
  const network = system.isSuccess ? system.data.network : undefined;
  const requiresToken = system.data?.access_token_required;
  const accessKnown = network === false || (network === true && typeof requiresToken === "boolean");
  const localAddress = new URL("http://127.0.0.1/v1");
  localAddress.port = window.location.port;
  const address = network ? new URL("/v1", window.location.origin) : localAddress;
  return (
    <Page guide="settings" title="Settings" lede="Connect another program, read how to connect Outpost’s Chat, or preview a lab data reset.">
      <section className="section settings-card" aria-labelledby="settings-chat-api">
        <h2 id="settings-chat-api" className="section__title">Local chat API</h2>
        <p>An <Link to={guideHref("docs/glossary.md", "api-application-programming-interface")}>API</Link> (application programming interface) is an agreed way for one program to ask another to do something. This one is a set of web addresses on the lab’s server; it lets a program, such as Outpost, list your models and ask one for a reply.</p>
        {system.isPending ? <Loading label="Reading the server mode" /> : !accessKnown &&
          <ErrorState error={system.error ?? new Error(network === true
            ? "The server did not report whether an access token is required."
            : "The server did not report its network mode.")} retry={() => void system.refetch()} />}
        {settings.isPending && <Loading label="Loading settings" />}
        {settings.isError && <ErrorState error={settings.error} retry={() => void settings.refetch()} />}
        {accessKnown && <>
          <p id="chat-api-risk">{network ? requiresToken
            ? "Use the address below from a program that can reach it. A connection from outside loopback needs the access token as a Bearer API key, even if the program runs on the lab computer."
            : "Switching this on lets anyone who can reach this address list models and request replies without an access token."
            : "Switching this on lets any program on this computer list your models and use your processor to generate replies without a key."}
            {" "}The lab still checks the request’s host and origin. Private models still need explicit confirmation.
          </p>
          {settings.data && <Explained id="settings.chat_api.switch">
            {control => <label className="choice">
              <input type="checkbox" role="switch" {...control} checked={settings.data.openai_api} aria-disabled={change.isPending || undefined}
                aria-label="Chat API" aria-describedby={`chat-api-risk ${control["aria-describedby"]}`} onChange={(event) => {
                  if (!change.isPending) change.mutate(event.target.checked);
                }} />
              Chat API {settings.data.openai_api ? "on" : "off"}
            </label>}
          </Explained>}
          <dl className="facts"><div><dt>Address for another program</dt><dd><code>{address.href}</code></dd></div></dl>
        </>}
        {change.isPending && <Loading label="Saving the setting" />}
        {change.isError && <ErrorState error={change.error} />}
        <p><Link to={guideForSettings.chat}>Read the chat API request example</Link></p>
        <p><Link to={guideForSettings.network}>Read how to reach the lab from another machine</Link></p>
      </section>
      {settings.data?.openai_api && accessKnown && <AvailableModels network={network} />}
      {accessKnown && <section className="section settings-card" aria-labelledby="settings-outpost">
        <h2 className="section__title" id="settings-outpost">Connect Outpost’s Chat</h2>
        {settings.data?.openai_api === false && <p className="note">Turn on the chat API here first to see the model names and use one in Outpost.</p>}
        <details className="settings-connection">
          <summary>How to connect Outpost to the lab</summary>
          <ol className="settings-steps">
            <li>Run Outpost’s server and the lab directly on the same computer. Outpost’s server sends the request to the saved address. Inside a container, its loopback address points back into that container.{network && " To use loopback in network mode, the lab must be listening on a loopback address."}</li>
            <li>In Outpost, open <strong>Settings</strong>, then <strong>Answers from your library</strong>. Expand <strong>More options</strong>.</li>
            <li>Paste {network ? <>the loopback address the lab is listening on, with its port and <code>/v1</code></> : "the lab address above"} into <strong>Server address</strong> and press Enter. Under <strong>Model</strong>, choose or type the exact name from the lab. Press Enter if you typed it.</li>
            <li>Turn on <strong>Write answers</strong> if it is off. In <strong>Chat</strong>, send a message. The lab can continue text. Keep <strong>Looking things up in Outpost</strong> off for this model.</li>
          </ol>
          <p>The replies are continuations of a script. A model trained to predict the next token can produce text that sounds like an answer even when it has the facts wrong.</p>
        </details>
      </section>}
      <McpServerCard />
      {network && requiresToken && system.data?.signed_in_with_cookie && <SignOut />}
      <ResetData />
      <ExplainPanel topic="chat_api" />
    </Page>
  );
}
