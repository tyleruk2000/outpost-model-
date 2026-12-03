import { Link, useParams } from "react-router";
import { Page } from "../../components/Page";
import { Bundle } from "./Bundle";
import { Catalogue } from "./Catalogue";
import "./corpus.css";

export function CorpusScreen() {
  const { bundleId } = useParams();
  return <Page title="Embeddings" lede="An embedding model, also called an encoder, turns questions and passages into lists of numbers that search can compare."
    actions={bundleId ? <Link className="button" to="/guides/embedding-lab">Preparation guide</Link> : undefined}>
    <div className="corpus corpus-stack">
      <nav className="corpus-view-switch" aria-label="Embeddings stages">
        <Link className="button" to="/embeddings" aria-current="page">Prepare</Link>
        <Link className="button" to="/embeddings/inspect">Inspect</Link>
        <Link className="button" to="/embeddings/evaluate">Evaluate</Link>
      </nav>
      {bundleId ? <Bundle key={bundleId} id={bundleId} /> : <Catalogue />}
      <p><Link to="/embeddings/inspect?base=minilm">Inspect the untouched MiniLM model</Link></p>
    </div>
  </Page>;
}
