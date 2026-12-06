import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";
import { type Limit } from "../../api/limits";
import { Explained } from "../../components/ControlHelp";
import { WithLimits } from "../../components/WithLimits";
import { authoriseChatHandoff, chatReturnPath, type ChatHandoff, openChatHandoff } from "./chatHandoff";
import { encodePortableReply, MAX_PORTABLE_REPLY_BYTES, readPortableReply } from "./portableReply";

export function PortableReplyExport({ receipt }: { receipt: ChatHandoff }) {
  const [confirmed, setConfirmed] = useState(false);
  const [message, setMessage] = useState<{ text: string; error: boolean }>();
  function download() {
    if (!confirmed || !authoriseChatHandoff(receipt)) return;
    try {
      const serial = encodePortableReply(receipt);
      const link = document.createElement("a");
      const url = URL.createObjectURL(new Blob([serial], { type: "application/json" }));
      link.href = url;
      link.download = "model-lab-chat-reply.json";
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
      setConfirmed(false);
      setMessage({ text: "Reply file prepared.", error: false });
    } catch (error) {
      setMessage({ text: error instanceof Error ? error.message : "Could not prepare a reply file.", error: true });
    }
  }
  return <details>
    <summary>Save reply as JSON</summary>
    <p>The file contains the full retained conversation, including private writing if present. Save it somewhere you control. Files can be reopened up to 2 MiB.</p>
    <Explained id="chat.export.understand">
      {control => <label className="choice"><input {...control} type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} />
        I understand this file contains the conversation
      </label>}
    </Explained>
    <Explained action="chat.export.download">
      {control => <button type="button" className="button button--small" {...control} disabled={!confirmed} onClick={download}>Download reply JSON</button>}
    </Explained>
    {message && <p role={message.error ? "alert" : "status"}>{message.text}</p>}
  </details>;
}

export function PortableReplyImport() {
  const navigate = useNavigate();
  const [file, setFile] = useState<File>();
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const reading = useRef<FileReader | null>(null);
  useEffect(() => () => {
    reading.current?.abort();
    reading.current = null;
  }, []);

  function openFile(replyLimit: Limit) {
    if (!file || !confirmed || reading.current) return;
    if (file.size > MAX_PORTABLE_REPLY_BYTES) {
      setError("The reply file exceeds the 2 MiB limit.");
      return;
    }
    setError(undefined);
    setBusy(true);
    const reader = new FileReader();
    reading.current = reader;
    reader.onerror = () => {
      if (reading.current !== reader) return;
      reading.current = null;
      setBusy(false);
      setError("Could not read the chosen reply file.");
    };
    reader.onload = () => {
      if (reading.current !== reader) return;
      reading.current = null;
      setBusy(false);
      try {
        if (!(reader.result instanceof ArrayBuffer)) throw new Error("Could not read the chosen reply file.");
        const serial = new TextDecoder("utf-8", { fatal: true }).decode(reader.result);
        const parsed = readPortableReply(serial, replyLimit);
        const opened = openChatHandoff({ ...parsed, imported: true, consent: { scope: "", confirmed: false } });
        if ("error" in opened) throw new Error(opened.error);
        void navigate(chatReturnPath(opened.key));
      } catch (problem) {
        setError(problem instanceof Error ? problem.message : "Could not open the reply file.");
      }
    };
    reader.readAsArrayBuffer(file);
  }

  return <details className="section recorded-chat">
    <summary>Open a saved reply file</summary>
    <p>Choose a Chat reply JSON file up to 2 MiB. It can contain private writing. Opening it keeps one record in this tab and reads the file locally.</p>
    <Explained id="chat.import.file">
      {control => <label className="field">
        <span className="field__label">Reply JSON file</span>
        <input {...control} type="file" accept="application/json,.json" disabled={busy} onChange={event => {
          setFile(event.target.files?.[0]);
          setConfirmed(false);
          setError(undefined);
        }} />
      </label>}
    </Explained>
    <Explained id="chat.import.permission">
      {control => <label className="choice"><input {...control} type="checkbox" checked={confirmed} disabled={!file || busy}
        onChange={event => setConfirmed(event.target.checked)} /> I have permission to open and read this file</label>}
    </Explained>
    {/* The reply length a file may hold is the server's limit, so the button waits for it. */}
    <WithLimits>{({ generation }) => <Explained action="chat.import.open">
      {control => <div><button type="button" className="button button--small" {...control} disabled={!file || !confirmed || busy}
        onClick={() => openFile(generation.gpt.max_new_tokens)}>Open reply JSON</button></div>}
    </Explained>}</WithLimits>
    {busy && <p role="status">Reading the reply file…</p>}
    {error && <p role="alert">{error}</p>}
  </details>;
}
