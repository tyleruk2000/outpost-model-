import { Link, useParams } from "react-router";
import { Page } from "../../components/Page";
import { Bundle } from "./Bundle";
import { Catalogue } from "./Catalogue";
import "./corpus.css";

export function CorpusScreen() {
  const { bundleId } = useParams();
  return <Page title="Embeddings" lede="Prepare the text and questions you’ll use to check document search."
    actions={bundleId ? <Link className="button" to="/guides/embedding-lab">Preparation guide</Link> : undefined}>
    <div className="corpus corpus-stack">
      <nav className="corpus-view-switch" aria-label="Embeddings stages">
        <Link className="button" to="/embeddings" aria-current="page">Prepare</Link>
        <Link className="button" to="/embeddings/inspect">Inspect</Link>
        <Link className="button" to="/embeddings/evaluate">Evaluate</Link>
      </nav>
      {bundleId ? <Bundle key={bundleId} id={bundleId} /> : <Catalogue />}
      <p><Link to="/embeddings/inspect?base=minilm">Open the untouched MiniLM encoder</Link> to see how it turns text into a vector.</p>
    </div>
  </Page>;
}
