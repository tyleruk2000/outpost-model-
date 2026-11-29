import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { ChatApiCompletion, ChatApiModels, LabSettings, PrivateModelWarning } from "../../api/types";
import { usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { ResetData } from "./ResetData";
import "./settings.css";

const settingsKey = ["settings"] as const;

function TryMessage({ model, warning }: { model?: string; warning?: PrivateModelWarning }) {
  const consent = usePrivateModelConsent(model, warning);
  const [message, setMessage] = useState("The rain fell on");
  const sending = useRef(false);
  const reply = useMutation({
    // Consent applies when Try it is pressed. Never queue this message for a reconnect.
    networkMode: "always",
    retry: false,
    mutationFn: (sent: { model: string; message: string; confirmed: boolean }) => api.post<ChatApiCompletion>("/v1/chat/completions", {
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
        <p className="section__note">Try it sends this message once to the selected model on this computer.</p>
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

function AvailableModels() {
  const [selected, setSelected] = useState("");
  const models = useQuery({
    queryKey: [...settingsKey, "models"],
    queryFn: ({ signal }) => api.get<ChatApiModels>("/v1/models", { signal }),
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
      <TryMessage model={current} warning={models.data?.data.find(model => model.id === current)?.privacy_warning} />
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
  const address = new URL("http://127.0.0.1/v1");
  address.port = window.location.port;
  return (
    <Page guide="settings" title="Settings" lede="Let another program on this computer talk to a model you trained.">
      <section className="section settings-card" aria-labelledby="settings-chat-api">
        <h2 id="settings-chat-api" className="section__title">Local chat API</h2>
        <p id="chat-api-risk">Switching this on lets any program on this computer list your models and use your processor to generate replies without a key.</p>
        {settings.isPending && <Loading label="Loading settings" />}
        {settings.isError && <ErrorState error={settings.error} retry={() => void settings.refetch()} />}
        {settings.data && (
          <label className="choice">
            <input type="checkbox" role="switch" checked={settings.data.openai_api} aria-disabled={change.isPending || undefined}
              aria-label="Chat API" aria-describedby="chat-api-risk" onChange={(event) => {
                if (!change.isPending) change.mutate(event.target.checked);
              }} />
            Chat API {settings.data.openai_api ? "on" : "off"}
          </label>
        )}
        {change.isPending && <Loading label="Saving the setting" />}
        {change.isError && <ErrorState error={change.error} />}
        <dl className="facts"><div><dt>Address for another program</dt><dd><code>{address.href}</code></dd></div></dl>
      </section>
      {settings.data?.openai_api && <AvailableModels />}
      <section className="section settings-card" aria-labelledby="settings-outpost">
        <h2 className="section__title" id="settings-outpost">Connect Outpost’s Chat</h2>
        {settings.data?.openai_api === false && <p className="note">Turn on the chat API here first to see the model names and use one in Outpost.</p>}
        <ol className="settings-steps">
          <li>Run Outpost’s server and the lab directly on the same computer. Outpost’s server sends the request to the saved address. Inside a container, its loopback address points back into that container.</li>
          <li>In Outpost, open <strong>Settings</strong>, then <strong>Answers from your library</strong>. Expand <strong>More options</strong>.</li>
          <li>Paste the lab address above into <strong>Server address</strong> and press Enter. Under <strong>Model</strong>, choose or type the exact name from the lab. Press Enter if you typed it.</li>
          <li>Turn on <strong>Write answers</strong> if it is off. In <strong>Chat</strong>, send a message. The lab can continue text. Keep <strong>Looking things up in Outpost</strong> off for this model.</li>
        </ol>
        <p>The replies are continuations of a script. A model trained to predict the next token can produce text that sounds like an answer even when it has the facts wrong.</p>
      </section>
      <ResetData />
      <ExplainPanel topic="chat_api" />
    </Page>
  );
}
