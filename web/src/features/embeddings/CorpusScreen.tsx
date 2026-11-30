import { Link, useParams } from "react-router";
import { Page } from "../../components/Page";
import { Bundle } from "./Bundle";
import { Catalogue } from "./Catalogue";
import "./corpus.css";

export function CorpusScreen() {
  const { bundleId } = useParams();
  return <Page title="Embeddings" lede="Prepare the text and questions you’ll use to check document search."
    actions={bundleId ? <Link className="button" to="/guides/embedding-lab">Preparation guide</Link> : undefined}>
    <div className="corpus">
      {bundleId ? <Bundle key={bundleId} id={bundleId} /> : <Catalogue />}
    </div>
  </Page>;
}
