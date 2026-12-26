import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import { LearningFlow } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { limitsQuery, useClassicJob, type FitResult } from "./api";
import { ClustersTab } from "./ClustersTab";
import { FitForm } from "./FitForm";
import { Results } from "./Results";
import { TimingsTab } from "./TimingsTab";
import "./classic.css";

export const classicGuide = guideHref("docs/concepts/classic-models.md");

const tabs = [
  { view: undefined, path: "/classic", label: "One question, five models" },
  { view: "clusters", path: "/classic/clusters", label: "Clusters" },
  { view: "timings", path: "/classic/timings", label: "Run timings" },
] as const;

function CompareTab() {
  const limits = useQuery(limitsQuery);
  const job = useClassicJob<FitResult>();
  const result = job.status?.state === "completed" ? job.status.result : undefined;
  return <>
    <section className="classic-section" aria-labelledby="classic-question-heading">
      <h2 id="classic-question-heading">The question: will the next token start a new word?</h2>
      <p>Not every model is a neural network. Many learn from a table of numbers: one row per example, one column per measured fact, and the answer to learn. On tables like that, tree-based models were still ahead of deep learning on medium-sized datasets in one large published benchmark (Grinsztajn and others, 2022, in <Link to={classicGuide + "#how-it-is-done-in-real-work-and-how-the-lab-differs"}>the guide</Link>). Here three such models answer one question about your own text, and so do the lab’s count model and, if you choose one, a GPT you trained: at each position, will the next token begin with a space, tab or new line?</p>
      <LearningFlow label="What one fit does" steps={[
        { label: "Rebuild the table", detail: "Reopen the count model’s training and held-back token IDs, check them against their fingerprints, and turn every position into a row of five numbers and a 0 or 1.",
          why: "Every model then learns from the same rows and is tested on the same held-back positions." },
        { label: "Fit three models", detail: "Logistic regression by gradient descent, decision trees of depths 1 to 6, and gradient boosting, all written out in NumPy on this computer’s CPU.",
          why: "Each learns from the training rows only; the held-back rows stay unseen." },
        { label: "Score everything alike", detail: "Each model gives each held-back position a chance of a word start; the log loss and accuracy are measured on the real answers.",
          why: "The same rows and the same measure make the numbers comparable." },
      ]} />
      {limits.isError ? <ErrorState error={limits.error} retry={() => void limits.refetch()} /> : limits.isPending ? <Loading label="Loading limits" /> : <FitForm limits={limits.data} job={job} />}
    </section>
    {result && limits.data && <Results key={job.status?.elapsed_seconds} data={result} learningRate={limits.data.learning_rate} />}
  </>;
}

/** The Classic models screen: one question answered by models that are not neural networks, clustering, and regression on run timings. */
export function ClassicModels() {
  const { view } = useParams();
  const limits = useQuery(limitsQuery);
  const known = view === undefined || view === "clusters" || view === "timings";
  return <Page title="Classic models" lede={<>Logistic regression, decision trees, gradient boosting, k-means and least squares: models that are not neural networks, fitted on your own data on this computer.
    They read what earlier steps saved: a count model from the <Link to="/ngram">N-gram lab</Link>, a trained GPT’s embedding rows, or your runs’ timings.</>}
    actions={<Link className="button" to={classicGuide}>Read the guide</Link>}>
    <div className="classic">
      <nav className="classic-tabs" aria-label="Classic models views">
        {tabs.map(tab => <Link key={tab.path} className="button" to={tab.path} aria-current={tab.view === view ? "page" : undefined}>{tab.label}</Link>)}
      </nav>
      {!known && <ErrorState error={new Error(`There is no view called “${view}”. Choose one of the views above.`)} />}
      {view === undefined && <CompareTab />}
      {view === "clusters" && (limits.isError ? <ErrorState error={limits.error} retry={() => void limits.refetch()} /> : limits.isPending ? <Loading label="Loading limits" /> : <ClustersTab limits={limits.data} />)}
      {view === "timings" && <TimingsTab />}
    </div>
  </Page>;
}
