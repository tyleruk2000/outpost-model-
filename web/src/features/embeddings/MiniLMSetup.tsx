import { useMutation, useQuery } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { Link } from "react-router";
import { formatBytes } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { miniLMApi, miniLMSetupQuery } from "./minilmApi";
import "./minilm.css";

export function MiniLMSetup() {
  const setup = useQuery(miniLMSetupQuery);
  const verify = useMutation({ mutationFn: miniLMApi.verify, retry: false });
  if (setup.isPending) return <Loading label="Checking local MiniLM setup" />;
  if (setup.isError) return <ErrorState error={setup.error} retry={() => void setup.refetch()} />;
  const { runtime_present: runtime, asset_directory_present: assets } = setup.data;
  return <section className="corpus-panel corpus-stack" aria-label="Local MiniLM setup">
    <h3 className="corpus-heading">Local MiniLM setup</h3>
    <p>{setup.data.repository} · {setup.data.licence} · {formatBytes(setup.data.total_bytes)} of pinned files</p>
    <p className="minilm-revision">Revision <code>{setup.data.revision}</code></p>
    {!runtime || !assets ? <Empty title="Local MiniLM files required"
      hint={!runtime && !assets ? "Set up the separate Python 3.13 environment and import the pinned FP32 files."
        : !runtime ? "Set up the separate Python 3.13 environment."
          : "Import the pinned FP32 model files from a local folder."}
      action={<Link to="/guides/embedding-training#adapt-the-pinned-minilm-encoder">Open the local setup instructions</Link>} /> : <>
      <p>The files and Python environment are present. The lab can check their revision and installed versions.</p>
      <div className="corpus-actions">
        <Explained action="embeddings.minilm.verify">{control => <button {...control} className="button" type="button" disabled={verify.isPending} onClick={() => verify.mutate()}>Verify local MiniLM</button>}</Explained>
        <Link to="/guides/embedding-training#adapt-the-pinned-minilm-encoder">Repeat the check in the terminal</Link>
      </div>
    </>}
    {verify.isPending && <Loading label="Verifying the pinned files and Python environment" />}
    {verify.isError && <ErrorState error={verify.error} />}
    {verify.data && <p role="status">Pinned model verified. Python {verify.data.runtime.python}.</p>}
  </section>;
}
