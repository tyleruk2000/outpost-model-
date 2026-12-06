import { useId } from "react";
import { Link } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";

// One graded pair from the field-station example (server/modellab/embeddings/authored.py):
// the brine-pump question and the passage graded 3, a direct answer.
const QUESTION = "How do I fill and prime the brine pump before powering it?";
const PASSAGE = "BRINE-410: Close the drain, pour 200 ml of clean brine into the priming cup, then turn the handle twice before switching on.";
const WIDTH = 32;

function Row({ kind, text }: { kind: string; text: string }) {
  return <li className="corpus-idea__row">
    <span className="corpus-idea__kind">{kind}</span>
    <q className="corpus-idea__text">{text}</q>
    <span className="corpus-idea__step" aria-hidden="true">→ encoder →</span>
    <span className="corpus-idea__vector">
      <span className="corpus-idea__cells" aria-hidden="true">
        {Array.from({ length: WIDTH }, (_, index) => <span key={index} />)}
      </span>
      <span className="corpus-muted">a list of {WIDTH} numbers</span>
    </span>
  </li>;
}

/** The idea beside the controls: two real texts from the example become two lists of numbers, and search compares the lists. */
export function SearchIdea() {
  const heading = useId();
  return <section className="corpus-panel corpus-idea" aria-labelledby={heading}>
    <h2 id={heading}>What embedding search does</h2>
    <p>Search has to decide which passage answers a question. An <GlossaryTerm term="encoder" /> is a small model that
      turns each text into a <GlossaryTerm term="vector">list of numbers</GlossaryTerm>. Search then compares the
      question’s list with every passage’s list and shows the closest first.</p>
    <figure className="corpus-idea__figure">
      <ol className="corpus-idea__rows" role="list">
        <Row kind="Question" text={QUESTION} />
        <Row kind="Passage" text={PASSAGE} />
      </ol>
      <figcaption>
        <strong>Compare the two lists:</strong> <GlossaryTerm term="cosine similarity" /> multiplies the matching
        numbers and adds them up (each list is first scaled to length 1). The result is 1 when the lists point the same
        way and smaller when they point apart. The boxes stand for the {WIDTH} numbers of the lab’s scratch encoder;
        Inspect can show the real ones for this question.
      </figcaption>
    </figure>
    <p className="corpus-muted"><GlossaryTerm term="BM25">Word search</GlossaryTerm> scores only words the two texts share.
      A cosine can be measured for any two texts, so an encoder can rank a passage that shares no words with the question.
      Whether it ranks the right one depends on training, which is what these pages measure. The scratch encoder reads
      at most 64 characters of each text.</p>
    <ol className="corpus-idea__next" aria-label="Where to go next">
      <li><b>Prepare</b> a corpus: passages search can return, and questions with graded passages. Open the field-station example above.</li>
      <li><Link to="/train?kind=embedding">Train</Link> the scratch encoder on it: it practises on the Train questions and their grades. A GPT, by contrast,
        practises <GlossaryTerm term="next-token prediction" /> on plain text.</li>
      <li><Link to="/embeddings/inspect">Inspect</Link> the numbers it makes for one question.</li>
      <li><Link to="/embeddings/evaluate">Evaluate</Link> whether the graded answer moved up after training, on questions kept out of training.</li>
    </ol>
  </section>;
}
