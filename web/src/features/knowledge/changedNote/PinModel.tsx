import { useState } from "react";
import { OllamaLocalOnly } from "../../../components/OllamaLocalOnly";
import { useMutation } from "@tanstack/react-query";
import { ControlHelp, Explained, useExplained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { knowledge } from "../api";
import { ModelPicker } from "../ModelPicker";
import type { Model } from "../types";
import { shortId } from "../../../components/recordNames";

export function PinModel({ onPinned }: { onPinned: (model: Model) => void }) {
  const [provider, setProvider] = useState("native");
  const connect = useMutation({ mutationFn: knowledge.connect });
  const result = connect.data;
  const pin = useExplained("knowledge.note.pin_ollama", "action");
  return <section className="kb-panel"><h3>Which model will answer every time?</h3>
    <p>Pin a saved lab GPT step or an installed local Ollama model. Each answer uses the same saved weights. A short-context model may be unable to fit the question and passage together.</p>
    <Explained id="knowledge.note.provider">
      {control => <label className="kb-single-field">Answer provider<select {...control} value={provider} disabled={connect.isPending} onChange={e => setProvider(e.target.value)}>
        <option value="native">Saved lab GPT</option><option value="ollama">Local Ollama</option></select></label>}
    </Explained>
    {provider === "native" ? <ModelPicker purpose="answer" disabled={false} onChange={() => {}} onPinned={item =>
      onPinned({kind:"native", run_id:item.run_id, step:item.step, expected_revision:item.revision})} /> :
      <>
        <Explained action="knowledge.note.connect">
          {control => <button {...control} className="button" disabled={connect.isPending} onClick={() => connect.mutate()}>Connect to local Ollama</button>}
        </Explained>
        {connect.isPending && <Loading label="Checking installed Ollama models" />}
        {connect.isError && <ErrorState error={connect.error} />}
        {result && !result.local_only_attested && <OllamaLocalOnly title="Pinning an Ollama model needs one setting first"
          check="Reload this page, choose Local Ollama as the answer provider and press Connect to local Ollama again: this box is gone and each installed model has its Pin model button." />}
        {result && !result.models.length && <Empty title="No eligible installed models" hint="Choose a saved lab GPT or connect again after installing a local model yourself." />}
        {result?.local_only_attested && !!result.models.length && <ControlHelp {...pin.help} />}
        {result?.local_only_attested && result.models.map(item => <button key={item.model} className="button" {...pin.control} data-action="knowledge.note.pin_ollama"
          onClick={() => onPinned({kind:"ollama", model:item.model, digest:item.digest})}>{`Pin model ${item.model} · ${shortId(item.digest, "digest")}`}</button>)}
      </>}
  </section>;
}
