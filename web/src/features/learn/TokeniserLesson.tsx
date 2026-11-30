import { useMutation } from "@tanstack/react-query";
import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { charCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { tokenBytes } from "../tokenisers/bpe";
import { ComparedTokens, CountPairs, DecodedText, JoinPair, ReadVocabularies } from "./TokeniserLessonSteps";
import { lessonTextLimit, runTokeniserLesson } from "./tokeniserLessonApi";
import "./tokeniserLesson.css";

const defaultCorpus = "hello\nhello\nhello\nhelp help";
const defaultText = "hello heloo";

const stages = {
  practice: { label: "Practice text", heading: "Choose what the tokenisers learn from", why: "The words and spaces you practise on determine which pieces the tokenisers can learn." },
  count: { label: "Count pairs", heading: "Count neighbouring pairs", why: "Counting shows which neighbours could become useful pieces because they appear together often." },
  merge: { label: "Merge", heading: "Join the pair", why: "Each join lets one piece take the place of two." },
  vocabulary: { label: "Vocabulary", heading: "Read the vocabulary", why: "A stable list lets the model look up the same piece every time it sees its ID." },
  encode: { label: "Encode", heading: "Turn new text into IDs", why: "The model receives these IDs as its input, so the way you split the text matters." },
  decode: { label: "Decode", heading: "Turn IDs back into text", why: "A model predicts IDs. The matching tokeniser turns those IDs into readable text." },
};

type Stage = keyof typeof stages;

export function TokeniserLesson() {
  const titleId = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  const focusNextStage = useRef(false);
  const [stage, setStage] = useState<Stage>("practice");
  const [roundIndex, setRoundIndex] = useState(0);
  const [corpus, setCorpus] = useState(defaultCorpus);
  const [text, setText] = useState(defaultText);
  const [codeOpen, setCodeOpen] = useState(false);
  const fit = useMutation({ mutationFn: runTokeniserLesson });
  const compare = useMutation({ mutationFn: runTokeniserLesson });

  useEffect(() => {
    if (focusNextStage.current) {
      focusNextStage.current = false;
      heading.current?.focus();
    }
  }, [stage, roundIndex]);

  const moveTo = (next: Stage, index = roundIndex) => {
    focusNextStage.current = true;
    setStage(next);
    setRoundIndex(index);
  };

  const corpusLength = charCount(corpus);
  const textLength = charCount(text);
  const result = fit.data;
  const encoding = compare.data?.encoding;
  const round = result?.rounds[roundIndex];
  const merge = result?.merges[roundIndex];
  const vocab = new Map(result?.vocabulary.bpe.map(token => [token.id, token]));
  const byteVocabulary = useMemo(() => tokenBytes(result?.merges ?? []), [result]);
  const nextRound = (result?.rounds.length ?? 0) > roundIndex + 1;

  const runFit = () => {
    if (!corpusLength || corpusLength > lessonTextLimit || fit.isPending) return;
    compare.reset();
    fit.mutate({ corpus }, { onSuccess: () => moveTo("count", 0) });
  };

  const runComparison = () => {
    if (!textLength || textLength > lessonTextLimit || compare.isPending) return;
    compare.mutate({ corpus, text });
  };

  const submit = (action: () => void) => (event: FormEvent) => {
    event.preventDefault();
    action();
  };

  return <section className="tokeniser-lesson" aria-labelledby={titleId}>
    <h3 id={titleId}>Build two tokenisers</h3>
    <p>A tokeniser gives pieces of text numbers, called IDs, so a model can read them. Build two versions from the same few words and see why they cut your next text differently.</p>
    <ol className="tokeniser-lesson__steps" aria-label="Steps in this experiment">
      {(Object.keys(stages) as Stage[]).map(key => <li key={key} aria-current={key === stage ? "step" : undefined}>{stages[key].label}</li>)}
    </ol>
    <div className="tokeniser-lesson__stage">
      <h4 ref={heading} tabIndex={-1}>{stages[stage].heading}</h4>
      <p className="tokeniser-lesson__why"><strong>Why?</strong> {stages[stage].why}</p>

      {stage === "practice" ? <>
        <p>Here the dataset is just the text in the box. Keep the example or change it. The lesson builds token lists from this text each time you run it.</p>
        <form className="tokeniser-lesson__form" onSubmit={submit(runFit)}>
          <label className="field">
            <span className="field__label">Practice text</span>
            <textarea className="field__input" rows={4} value={corpus} spellCheck={false} disabled={fit.isPending} aria-describedby={`${titleId}-practice-hint`}
              onChange={event => { setCorpus(event.target.value); fit.reset(); compare.reset(); }} />
          </label>
          <p className="tokeniser-lesson__hint" id={`${titleId}-practice-hint`}>{!corpusLength ? "Add some practice text to start." : `Up to ${lessonTextLimit} characters · ${corpusLength} entered`}</p>
          <button type="submit" className="button button--primary" disabled={!corpusLength || corpusLength > lessonTextLimit || fit.isPending}>Run lesson</button>
        </form>
        <p className="tokeniser-lesson__hint">Run lesson fits both tokenisers and records each count and join so you can replay them. The tokenisers live in this lesson. The lab does not save them or begin model training.</p>
        {fit.isPending ? <Loading label="Fitting both tokenisers" /> : null}
        {fit.isError ? <ErrorState error={fit.error} retry={runFit} /> : null}
      </> : null}

      {stage === "count" && round ? <>
        <CountPairs round={round} index={roundIndex} vocabulary={vocab} byteVocabulary={byteVocabulary} canMerge={!!merge} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" onClick={() => roundIndex ? moveTo("merge", roundIndex - 1) : moveTo("practice")}>Back</button>
          {merge ? <button type="button" className="button button--primary" onClick={() => moveTo("merge")}>Apply this merge</button>
            : <button type="button" className="button button--primary" onClick={() => moveTo("vocabulary")}>See the vocabulary</button>}
        </div>
      </> : null}

      {stage === "merge" && merge && round ? <>
        <JoinPair merge={merge} round={round} byteVocabulary={byteVocabulary} hitLimit={!nextRound} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" onClick={() => moveTo("count")}>Back</button>
          {nextRound ? <button type="button" className="button button--primary" onClick={() => moveTo("count", roundIndex + 1)}>Count again</button>
            : <button type="button" className="button button--primary" onClick={() => moveTo("vocabulary")}>See the vocabulary</button>}
        </div>
      </> : null}

      {stage === "vocabulary" && result ? <>
        <ReadVocabularies result={result} byteVocabulary={byteVocabulary} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" onClick={() => moveTo(merge ? "merge" : "count")}>Back</button>
          <button type="button" className="button button--primary" onClick={() => moveTo("encode")}>Try new text</button>
        </div>
      </> : null}

      {stage === "encode" && result ? <>
        <p>To encode is to turn text into IDs. The tokenisers use the vocabulary and rules from your practice text. Predict what the different spelling in <code>heloo</code> will do, then run both on the text below.</p>
        <form className="tokeniser-lesson__form" onSubmit={submit(runComparison)}>
          <label className="field">
            <span className="field__label">New text</span>
            <textarea className="field__input" rows={2} value={text} spellCheck={false} disabled={compare.isPending} aria-describedby={`${titleId}-encode-hint`}
              onChange={event => { setText(event.target.value); compare.reset(); }} />
          </label>
          <p className="tokeniser-lesson__hint" id={`${titleId}-encode-hint`}>{!textLength ? "Type something to see its pieces." : `Up to ${lessonTextLimit} characters · ${textLength} entered`}</p>
          <button type="submit" className="button button--primary" disabled={!textLength || textLength > lessonTextLimit || compare.isPending}>Encode both ways</button>
        </form>
        {compare.isPending ? <Loading label="Encoding the new text" /> : null}
        {compare.isError ? <ErrorState error={compare.error} retry={runComparison} /> : null}
        {encoding && !compare.isPending ? <ComparedTokens encoding={encoding} merges={result.merges} byteVocabulary={byteVocabulary} /> : null}
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" disabled={compare.isPending} onClick={() => moveTo("vocabulary")}>Back</button>
          {encoding && !compare.isPending ? <button type="button" className="button button--primary" onClick={() => moveTo("decode")}>Decode the IDs</button> : null}
        </div>
      </> : null}

      {stage === "decode" && encoding ? <>
        <DecodedText encoding={encoding} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" onClick={() => moveTo("encode")}>Back</button>
          <button type="button" className="button button--primary" onClick={() => moveTo("practice", 0)}>Try different practice text</button>
        </div>
      </> : null}
    </div>
    <details onToggle={event => setCodeOpen(event.currentTarget.open)}>
      <summary>Read the Python that runs this lesson</summary>
      {codeOpen ? <div className="tokeniser-lesson__code">
        <CodeExcerpt name="char_tokeniser" disclosureTitle="Character vocabulary and lookup" />
        <CodeExcerpt name="bpe_train" disclosureTitle="Counting pairs and learning byte-pair merges" />
        <CodeExcerpt name="bpe_encode" disclosureTitle="Encoding and decoding with byte-pair rules" />
      </div> : null}
    </details>
  </section>;
}
