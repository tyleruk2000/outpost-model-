import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { knowledge } from "../api";
import { ModelPicker } from "../ModelPicker";
import { short } from "../Teaching";
import type { Model } from "../types";

export function PinModel({ onPinned }: { onPinned: (model: Model) => void }) {
  const [provider, setProvider] = useState("native");
  const connect = useMutation({ mutationFn: knowledge.connect });
  const result = connect.data;
  return <section className="kb-panel"><h3>Which model will answer every time?</h3>
    <p>Pin a saved lab GPT step or an installed local Ollama model. Each answer uses the same saved weights. A short-context model may be unable to fit the question and passage together.</p>
    <label className="kb-single-field">Answer provider<select value={provider} disabled={connect.isPending} onChange={e => setProvider(e.target.value)}>
      <option value="native">Saved lab GPT</option><option value="ollama">Local Ollama</option></select></label>
    {provider === "native" ? <ModelPicker purpose="answer" disabled={false} onChange={() => {}} onPinned={item =>
      onPinned({kind:"native", run_id:item.run_id, step:item.step, expected_revision:item.revision})} /> :
      <>
        <button className="button" disabled={connect.isPending} onClick={() => connect.mutate()}>Connect to local Ollama</button>
        {connect.isPending && <Loading label="Checking installed Ollama models" />}
        {connect.isError && <ErrorState error={connect.error} />}
        {result && !result.local_only_attested && <p>Local-only generation requires the operator to disable Ollama cloud features and set MODELLAB_OLLAMA_LOCAL_ONLY=1.</p>}
        {result && !result.models.length && <Empty title="No eligible installed models" hint="Choose a saved lab GPT or connect again after installing a local model yourself." />}
        {result?.local_only_attested && result.models.map(item => <button key={item.model} className="button"
          onClick={() => onPinned({kind:"ollama", model:item.model, digest:item.digest})}>Pin {item.model} · {short(item.digest)}</button>)}
      </>}
  </section>;
}
