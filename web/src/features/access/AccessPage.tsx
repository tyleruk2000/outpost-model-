import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { api, ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { ErrorState } from "../../components/StateViews";
import { requireAccess } from "../../api/accessSession";
import "./AccessPage.css";

export function AccessPage() {
  const queries = useQueryClient();
  const [token, setToken] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!token.trim() || waiting) return;
    setWaiting(true);
    setError(null);
    try {
      await api.post("/api/access", { token: token.trim() });
      await queries.cancelQueries();
      queries.clear();
      requireAccess(false);
    } catch (problem) {
      setError(problem instanceof ApiError ? problem : new Error("Could not open the lab. Try again."));
      setWaiting(false);
    }
  }
  return <main className="access-page">
    <h1>Open Model lab</h1>
    <p>This lab runs on another computer. Enter its access token to use it from this browser.</p>
    <form className="form-panel__form" onSubmit={submit}>
      <Explained id="access.signin.token">
        {control => <label className="field"><span className="field__label">Access token</span>
          <input {...control} className="field__input" type="password" value={token} autoFocus required autoComplete="off"
            spellCheck={false} onChange={event => setToken(event.target.value)} /></label>}
      </Explained>
      <Explained action="access.signin.open">
        {control => <button {...control} className="button button--primary" disabled={!token.trim() || waiting}>Open lab</button>}
      </Explained>
      {waiting && <p role="status">Checking your token…</p>}
      {error && <ErrorState error={error} />}
    </form>
    <details><summary>Where do I find the token?</summary>
      <p>On the computer running the lab, look in the terminal where you started it. The first start prints the token. Later starts print the path to the file that holds it. If someone else runs the lab, ask them for the token.</p>
    </details>
    <ExplainPanel topic="network_access" />
  </main>;
}
