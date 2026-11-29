import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { ChatApiCompletion, ChatApiModels, LabSettings } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import "./settings.css";

const settingsKey = ["settings"] as const;

function TryMessage({ model }: { model: string }) {
  const [message, setMessage] = useState("The rain fell on");
  const reply = useMutation({
    retry: false,
    mutationFn: () => api.post<ChatApiCompletion>("/v1/chat/completions", {
      model,
      messages: [{ role: "user", content: message }],
      stream: false,
      max_tokens: 32,
    }),
  });
  return (
    <form className="section" onSubmit={(event) => {
      event.preventDefault();
      if (message.trim() && !reply.isPending) reply.mutate();
    }}>
      <label className="field">
        <span className="field__label">Message</span>
        <textarea className="field__input" rows={2} value={message} disabled={reply.isPending} onChange={(event) => {
          setMessage(event.target.value);
          reply.reset();
        }} />
      </label>
      <p className="section__note">Try it sends this message once to the selected model on this computer.</p>
      <div><button type="submit" className="button button--primary" disabled={!message.trim()} aria-disabled={reply.isPending || undefined}>Try it</button></div>
      {reply.isPending && <Loading label="Waiting for the reply" />}
      {reply.isError && <ErrorState error={reply.error} />}
      <div aria-live="polite">
        {reply.data && <>
          <h3 className="section__title">Reply</h3>
          <p className="settings-reply">{reply.data.choices[0].message.content || "The model returned an empty line."}</p>
        </>}
      </div>
    </form>
  );
}

function AvailableModels() {
  const [selected, setSelected] = useState("");
  const models = useQuery({
    queryKey: [...settingsKey, "models"],
    queryFn: ({ signal }) => api.get<ChatApiModels>("/v1/models", { signal }),
  });
  if (models.isPending) return <Loading label="Loading model names" />;
  if (models.isError) return <ErrorState error={models.error} retry={() => void models.refetch()} />;
  const names = models.data.data.map((model) => model.id);
  const current = names.includes(selected) ? selected : names[0];
  return (
    <section className="section settings-card" aria-labelledby="settings-models">
      <div className="section__header">
        <h2 className="section__title" id="settings-models">Available models</h2>
        <button className="button button--small" type="button" disabled={models.isFetching}
          onClick={() => void models.refetch()}>Refresh model names</button>
      </div>
      {current === undefined ? (
        <Empty title="No models yet" hint="A run appears here once a model that can write text has saved a checkpoint or snapshot."
          action={<Link to="/train">Train a model</Link>} />
      ) : (
        <>
          <label className="field">
            <span className="field__label">Model</span>
            <select className="field__input field__input--mono" value={current} onChange={(event) => setSelected(event.target.value)}>
              {names.map((name) => <option value={name} key={name}>{name}</option>)}
            </select>
          </label>
          <TryMessage key={current} model={current} />
        </>
      )}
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
    <Page title="Settings" lede="Let another program on this computer talk to a model you trained.">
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
          <li>Run Outpost’s server and the lab directly on the same computer. Inside a container, the loopback address points back into that container.</li>
          <li>In Outpost, open <strong>Settings</strong>, then <strong>Answers from your library</strong>. Expand <strong>More options</strong>.</li>
          <li>Paste the lab address above into <strong>Server address</strong> and press Enter. Under <strong>Model</strong>, choose or type the exact name from the lab. Press Enter if you typed it.</li>
          <li>Turn on <strong>Write answers</strong> if it is off. Open <strong>Chat</strong> in Outpost and send a message.</li>
        </ol>
        <p>The replies are continuations of a script. A model trained to predict the next token can produce text that sounds like an answer even when it has the facts wrong.</p>
      </section>
      <ExplainPanel topic="chat_api" />
    </Page>
  );
}
