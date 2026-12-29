/**
 * Look for Ollama on this computer, only when the person presses the button: what a model
 * run in the Agents lab needs, and the fixed script that needs no model, so this step is
 * never a dead end. It asks Ollama for its model list (`POST /api/agents/connect`) and
 * sends no task.
 */
import { useMutation } from "@tanstack/react-query";
import { Link } from "react-router";
import { api } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { OllamaLocalOnly } from "../../../components/OllamaLocalOnly";
import { Loading } from "../../../components/StateViews";
import type { Connection } from "../../agents";

export function OllamaCheck() {
  const look = useMutation({ mutationFn: () => api.post<Connection>("/api/agents/connect") });
  const tools = look.data?.models.filter(model => model.tools) ?? [];
  return <div className="course-widget course-ollama">
    <Explained action="courses.ollama.look">
      {control => <button {...control} type="button" className="button" disabled={look.isPending} onClick={() => look.mutate()}>Look for Ollama on this computer</button>}
    </Explained>
    {look.isPending && <Loading label="Asking the Ollama on this computer for its models" />}
    {look.isError && <p className="course-missing" role="status">No Ollama answered on this computer ({look.error.message}). That is fine: use the fixed script below.</p>}
    {look.data && !look.data.local_only_attested && <OllamaLocalOnly title="Model runs need one setting first"
      check="Reload this page and press Look for Ollama on this computer again: this box is gone and the lesson says whether one of your models lists tool calling." />}
    {look.data?.local_only_attested && (tools.length > 0
      ? <p className="course-missing" role="status">Ollama {look.data.version ?? ""} is ready, with {tools.map(model => model.name).join(", ")} listing tool calling. You can run “Model chooses each action”.</p>
      : <p className="course-missing" role="status">Ollama answered, but none of its installed models lists tool calling. Use the fixed script below; the lab never downloads a model.</p>)}
    <p className="course-widget__note"><strong>Without a model:</strong> in <Link to="/agents/browser?task=basil-injection">the Browser agent tab</Link>, choose Fixed script as the Way to do the task and press Run this browser task. Code written in advance does the task and the same check reads the shop. It calls no model, so it works with Ollama absent.</p>
  </div>;
}
