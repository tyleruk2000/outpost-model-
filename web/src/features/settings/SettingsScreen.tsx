import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { systemQuery } from "../../api/queries";
import { api } from "../../api/client";
import type { ChatApiCompletion, ChatApiModels, LabSettings, PrivateModelWarning } from "../../api/types";
import { usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { guideForSettings } from "../guides/guideSlugs";
import { ResetData } from "./ResetData";
import "./settings.css";

const settingsKey = ["settings"] as const;

function TryMessage({ model, warning, completionPath }: { model?: string; warning?: PrivateModelWarning; completionPath: string }) {
  const consent = usePrivateModelConsent(model, warning);
  const [message, setMessage] = useState("The rain fell on");
  const sending = useRef(false);
  const reply = useMutation({
    // Consent applies when Try it is pressed. Never queue this message for a reconnect.
    networkMode: "always",
    retry: false,
    mutationFn: (sent: { model: string; message: string; confirmed: boolean }) => api.post<ChatApiCompletion>(completionPath, {
      model: sent.model,
      ...(sent.confirmed ? { confirm_private: true } : {}),
      messages: [{ role: "user", content: sent.message }],
      stream: false,
      max_tokens: 32,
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
        <label className="field">
          <span className="field__label">Message</span>
          <textarea className="field__input" rows={2} value={message} onChange={(event) => setMessage(event.target.value)} />
        </label>
        <p className="section__note">Try it sends this message once to the selected model on the computer running the lab.</p>
        {consent.notice}
        <div><button type="submit" className="button button--primary" disabled={consent.blocked || !message.trim()} aria-disabled={reply.isPending || undefined}>Try it</button></div>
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
        <button className="button button--small" type="button" aria-disabled={models.isFetching || undefined} onClick={() => {
          if (!models.isFetching) void models.refetch({ cancelRefetch: false });
        }}>Refresh model names</button>
      </div>
      {models.isFetching && <Loading label="Loading model names" />}
      {models.isError && <ErrorState error={models.error} />}
      {models.data && !current && (
        <Empty title="No models yet" hint="A run appears here once a model that can write text has saved a checkpoint or snapshot."
          action={<Link to="/train">Train a model</Link>} />
      )}
      {current && (
        <label className="field">
          <span className="field__label">Model</span>
          <select className="field__input field__input--mono" value={current} onChange={(event) => setSelected(event.target.value)}>
            {names.map((name) => <option value={name} key={name}>{name}</option>)}
          </select>
        </label>
      )}
      <TryMessage completionPath={network ? "/api/settings/chat/completions" : "/v1/chat/completions"} model={current} warning={models.data?.data.find(model => model.id === current)?.privacy_warning} />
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
  const localAddress = new URL("http://127.0.0.1/v1");
  localAddress.port = window.location.port;
  const address = network ? new URL("/v1", window.location.origin) : localAddress;
  return (
    <Page guide="settings" title="Settings" lede="Let another program talk to a model you trained.">
      <section className="section settings-card" aria-labelledby="settings-chat-api">
        <h2 id="settings-chat-api" className="section__title">Local chat API</h2>
        {system.isPending ? <Loading label="Reading the server mode" /> : typeof network !== "boolean" &&
          <ErrorState error={system.error ?? new Error("The server did not report its network mode.")} retry={() => void system.refetch()} />}
        {settings.isPending && <Loading label="Loading settings" />}
        {settings.isError && <ErrorState error={settings.error} retry={() => void settings.refetch()} />}
        {typeof network === "boolean" && <>
          <p id="chat-api-risk">{network
            ? "Use the address below from a program that can reach it. Only a loopback connection is exempt from the access token. Other connections need the token as a Bearer API key, even from a program on the lab computer."
            : "Switching this on lets any program on this computer list your models and use your processor to generate replies without a key."}</p>
          {settings.data && <label className="choice">
            <input type="checkbox" role="switch" checked={settings.data.openai_api} aria-disabled={change.isPending || undefined}
              aria-label="Chat API" aria-describedby="chat-api-risk" onChange={(event) => {
                if (!change.isPending) change.mutate(event.target.checked);
              }} />
            Chat API {settings.data.openai_api ? "on" : "off"}
          </label>}
          <dl className="facts"><div><dt>Address for another program</dt><dd><code>{address.href}</code></dd></div></dl>
        </>}
        {change.isPending && <Loading label="Saving the setting" />}
        {change.isError && <ErrorState error={change.error} />}
        <p><Link to={guideForSettings.chat}>Read the chat API request example</Link></p>
        <p><Link to={guideForSettings.network}>Read how to reach the lab from another machine</Link></p>
      </section>
      {settings.data?.openai_api && typeof network === "boolean" && <AvailableModels network={network} />}
      {typeof network === "boolean" && <section className="section settings-card" aria-labelledby="settings-outpost">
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
      <ResetData />
      <ExplainPanel topic="chat_api" />
    </Page>
  );
}
