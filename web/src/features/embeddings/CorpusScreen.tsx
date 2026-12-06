import { Link, useParams } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { Bundle } from "./Bundle";
import { Catalogue } from "./Catalogue";
import "./corpus.css";

export function CorpusScreen() {
  const { bundleId } = useParams();
  return <Page title="Embeddings" lede={<>An <dfn>embedding model</dfn>, also called an <GlossaryTerm term="Encoder">encoder</GlossaryTerm>, turns whole questions and
      passages into lists of numbers (<GlossaryTerm term="Vector">vectors</GlossaryTerm>) that search can compare. This is not the
      same use of the word as a <GlossaryTerm term="Embedding">token embedding</GlossaryTerm>, the row of numbers a GPT looks up for each token.</>}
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
