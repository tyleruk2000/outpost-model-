import { useMutation } from "@tanstack/react-query";
import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { Explained } from "../../components/ControlHelp";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { charCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { tokenBytes } from "../tokenisers/index.bpe";
import { exampleNewText, examplePracticeText } from "../tokenisers/index.methodExample";
import { FittingReplay } from "./TokeniserLessonReplay";
import { ComparedTokens, DecodedText, FrozenRules, ReadVocabularies } from "./TokeniserLessonSteps";
import { lessonTextLimit, runTokeniserLesson, type TokeniserLessonResult } from "./tokeniserLessonApi";
import { fittingFrames, sourceCharacters } from "./tokeniserLessonOrigin";
import "./tokeniserLesson.css";

const unicodeCorpus = "café 🙂\ncafé 🙂\ncafé 🙂";

const stages = {
  practice: { label: "Practice text", heading: "Choose what the tokenisers learn from", why: "The words and spaces you practise on determine which tokens the tokenisers can learn." },
  count: { label: "Count pairs", heading: "Count neighbouring pairs", why: "Repeated neighbours are candidates for a reusable join. The highlighted bytes show which places in your text contribute to the count." },
  merge: { label: "Merge", heading: "Join the pair", why: "Each join lets one token take the place of two. The join adds one available ID and can shorten the text’s list of tokens many times." },
  vocabulary: { label: "Vocabulary", heading: "Read the vocabulary", why: "A stable list lets a model look up the same token every time it sees its ID." },
  encode: { label: "Encode", heading: "Turn new text into IDs", why: "A model receives a list of IDs. The rules learnt from practice decide where the new text is cut." },
  decode: { label: "Decode", heading: "Turn IDs back into text", why: "A model predicts IDs. The matching tokeniser turns those IDs into readable text." },
};

type Stage = keyof typeof stages;

export function TokeniserLesson() {
  const titleId = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  const focusNextStage = useRef(false);
  const [stage, setStage] = useState<Stage>("practice");
  const [roundIndex, setRoundIndex] = useState(0);
  const [corpus, setCorpus] = useState(examplePracticeText);
  const [text, setText] = useState(exampleNewText);
  const [codeOpen, setCodeOpen] = useState(false);
  const [fitted, setFitted] = useState<{ corpus: string; result: TokeniserLessonResult } | null>(null);
  const fit = useMutation({ mutationFn: runTokeniserLesson });
  const compare = useMutation({ mutationFn: runTokeniserLesson });

  useEffect(() => {
    if (focusNextStage.current) {
      focusNextStage.current = false;
      heading.current?.focus();
    }
  }, [stage, roundIndex, fitted]);

  const moveTo = (next: Stage, index = roundIndex) => {
    if (next === stage && index === roundIndex) {
      heading.current?.focus();
      return;
    }
    focusNextStage.current = true;
    setStage(next);
    setRoundIndex(index);
  };

  const corpusLength = charCount(corpus);
  const textLength = charCount(text);
  const result = fitted?.result;
  const encoding = compare.data?.encoding;
  const frames = useMemo(() => result ? fittingFrames(result) : [], [result]);
  const merge = result?.merges[roundIndex];
  const byteVocabulary = useMemo(() => tokenBytes(result?.merges ?? []), [result]);
  const characters = useMemo(() => sourceCharacters(fitted?.corpus ?? ""), [fitted?.corpus]);
  const canCountAgain = roundIndex + 1 < frames.length && !(result?.outcome === "merge_limit" && roundIndex + 2 === frames.length);
  const editingDraft = fitted !== null && corpus !== fitted.corpus;

  const runFit = () => {
    if (!corpusLength || corpusLength > lessonTextLimit || fit.isPending) return;
    compare.reset();
    fit.mutate({ corpus }, { onSuccess: (result, input) => {
      focusNextStage.current = true;
      setStage("count");
      setRoundIndex(0);
      setFitted({ corpus: input.corpus, result });
    } });
  };

  const runComparison = () => {
    if (!fitted || !textLength || textLength > lessonTextLimit || compare.isPending) return;
    compare.mutate({ corpus: fitted.corpus, text });
  };

  // The practice text the example replaced, so pressing the example never loses typed text.
  const [replacedCorpus, setReplacedCorpus] = useState<string>();
  const editCorpus = (newCorpus: string) => {
    setCorpus(newCorpus);
    if (fit.isError) fit.reset();
  };
  const chooseExample = () => {
    if (corpus !== unicodeCorpus) setReplacedCorpus(corpus);
    editCorpus(unicodeCorpus);
  };
  const bringBack = () => {
    if (replacedCorpus === undefined) return;
    // An example the person has edited is their work too: it is set aside in its turn.
    setReplacedCorpus(corpus !== unicodeCorpus ? corpus : undefined);
    editCorpus(replacedCorpus);
  };

  const submit = (action: () => void) => (event: FormEvent) => {
    event.preventDefault();
    action();
  };

  const editor = <form className="tokeniser-lesson__form" onSubmit={submit(runFit)}>
    <Explained id="learn.tokeniser.practice_text">
      {control => <>
        <label className="field">
          <span className="field__label">Practice text</span>
          <textarea {...control} className="field__input" rows={stage === "practice" ? 4 : 3} value={corpus} spellCheck={false} disabled={fit.isPending}
            aria-describedby={`${control["aria-describedby"]} ${titleId}-practice-hint`} onChange={event => editCorpus(event.target.value)} />
        </label>
        <p className="tokeniser-lesson__hint" id={`${titleId}-practice-hint`}>{!corpusLength ? "Add some practice text to start." : `Up to ${lessonTextLimit} characters · ${corpusLength} entered`}</p>
      </>}
    </Explained>
    {stage === "practice" && replacedCorpus !== undefined ? <p role="status">Your previous practice text is kept on this page until you leave the lesson.</p> : null}
    {stage !== "practice" && editingDraft ? <p role="status">The recording still shows the previous practice text. Run again to use your edits.</p> : null}
    <div className="tokeniser-lesson__actions">
      <Explained action="learn.tokeniser.fit">
        {control => <button {...control} type="submit" className="button button--primary" disabled={!corpusLength || corpusLength > lessonTextLimit || fit.isPending || (stage !== "practice" && !editingDraft)}>
          {stage === "practice" ? "Run lesson" : "Fit edited practice text"}
        </button>}
      </Explained>
      {stage === "practice" ? <Explained action="learn.tokeniser.accent_example">
        {control => <button {...control} type="button" className="button" disabled={fit.isPending} onClick={chooseExample}>Use an accent and emoji example</button>}
      </Explained> : null}
      {stage === "practice" && replacedCorpus !== undefined ? <Explained action="learn.tokeniser.bring_back">
        {control => <button {...control} type="button" className="button" disabled={fit.isPending} onClick={bringBack}>Bring back the previous text</button>}
      </Explained> : null}
    </div>
    {fit.isPending ? <Loading label="Fitting both tokenisers" /> : null}
    {fit.isError ? <ErrorState error={fit.error} retry={runFit} /> : null}
  </form>;

  const canOpen = (key: Stage) => !fit.isPending && !compare.isPending && (
    key === "practice" || (!!result
      && (key !== "merge" || result.merges.length > 0)
      && (key !== "decode" || !!encoding))
  );

  return <section className="tokeniser-lesson" aria-labelledby={titleId}>
    <h3 id={titleId}>Build two tokenisers</h3>
    <p>A tokeniser gives pieces of text numbers called IDs. Build two from the same examples. Then follow one token back to the practice data and compare how the rules cut a new text.</p>
    <nav aria-label="Tokeniser lesson stages">
      <ol className="tokeniser-lesson__steps" aria-label="Steps in this experiment">
        {(Object.keys(stages) as Stage[]).map(key => <li key={key}>
          <button type="button" className="selectable" data-no-explain="navigation" disabled={!canOpen(key)} aria-current={key === stage ? "step" : undefined}
            onClick={() => moveTo(key, key === "merge" && !merge ? Math.max(0, (result?.merges.length ?? 0) - 1) : roundIndex)}>
            {stages[key].label}
          </button>
        </li>)}
      </ol>
    </nav>
    <div className="tokeniser-lesson__stage">
      <h4 ref={heading} tabIndex={-1}>{stages[stage].heading}</h4>
      <p className="tokeniser-lesson__why"><strong>Why?</strong> {stages[stage].why}</p>

      {stage === "practice" ? <>
        <p>Here the dataset is just the practice text in the box. Start with the example or add your own.</p>
        {editor}
        <details>
          <summary>What does fitting do?</summary>
          <p>Character collects unique characters. Byte-pair starts with the 256 possible bytes and learns rules to join common neighbours. The lesson records the actual calculations so you can replay them. It keeps them here for the experiment without saving tokenisers to the catalogue or training a model.</p>
        </details>
      </> : null}

      {(stage === "count" || stage === "merge") && result && fitted ? <>
        <FittingReplay key={fitted.corpus} result={result} frames={frames} step={roundIndex} onStep={step => {
          setRoundIndex(step);
          if (stage === "merge" && !result.merges[step]) setStage("count");
        }} editor={editor} characters={characters} byteVocabulary={byteVocabulary} showRule={stage === "merge"} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" data-no-explain="navigation" disabled={fit.isPending} onClick={() => stage === "merge" ? moveTo("count")
            : roundIndex ? moveTo("merge", roundIndex - 1) : moveTo("practice")}>Back</button>
          {stage === "count" && merge ? <button type="button" className="button button--primary" data-no-explain="navigation" disabled={fit.isPending} onClick={() => moveTo("merge")}>See the winning pair join</button>
            : stage === "merge" && canCountAgain
              ? <button type="button" className="button button--primary" data-no-explain="navigation" disabled={fit.isPending} onClick={() => moveTo("count", roundIndex + 1)}>Count again</button>
              : <button type="button" className="button button--primary" data-no-explain="navigation" disabled={fit.isPending} onClick={() => moveTo("vocabulary")}>See the vocabulary</button>}
        </div>
      </> : null}

      {stage === "vocabulary" && result ? <>
        <ReadVocabularies result={result} characters={characters} byteVocabulary={byteVocabulary} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" data-no-explain="navigation" onClick={() => moveTo(merge ? "merge" : "count")}>Back</button>
          <button type="button" className="button button--primary" data-no-explain="navigation" onClick={() => moveTo("encode")}>Try new text</button>
        </div>
      </> : null}

      {stage === "encode" && result ? <>
        <p>Encoding turns text into IDs. Predict what changing <code>hello</code> to <code>heloo</code> will do, then compare the two tokenisers.</p>
        <div className="lesson-origin-columns">
          <form className="tokeniser-lesson__form lesson-origin-panel" onSubmit={submit(runComparison)}>
            <Explained id="learn.tokeniser.new_text">
              {control => <>
                <label className="field">
                  <span className="field__label">New text</span>
                  <textarea {...control} className="field__input" rows={3} value={text} spellCheck={false} disabled={compare.isPending} aria-describedby={`${control["aria-describedby"]} ${titleId}-encode-hint`}
                    onChange={event => { setText(event.target.value); compare.reset(); }} />
                </label>
                <p className="tokeniser-lesson__hint" id={`${titleId}-encode-hint`}>{!textLength ? "Type something to see its tokens." : `Up to ${lessonTextLimit} characters · ${textLength} entered`}</p>
              </>}
            </Explained>
            {editingDraft ? <p>The rules below come from the last fitted practice text. Fit any edits there first to use new rules.</p> : null}
            <Explained action="learn.tokeniser.encode">
              {control => <button {...control} type="submit" className="button button--primary" disabled={!textLength || textLength > lessonTextLimit || compare.isPending}>Encode both ways</button>}
            </Explained>
            {compare.isPending ? <Loading label="Encoding the new text" /> : null}
            {compare.isError ? <ErrorState error={compare.error} retry={runComparison} /> : null}
            <details>
              <summary>Where does each new token come from?</summary>
              <p>Practice text establishes reusable rules. Encoding applies those rules to the bytes you type here, so every output token covers a span of this new input.</p>
            </details>
          </form>
          <FrozenRules result={result} />
        </div>
        {encoding && !compare.isPending ? <ComparedTokens encoding={encoding} merges={result.merges} byteVocabulary={byteVocabulary} text={text} /> : null}
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" data-no-explain="navigation" disabled={compare.isPending} onClick={() => moveTo("vocabulary")}>Back</button>
          {encoding && !compare.isPending ? <button type="button" className="button button--primary" data-no-explain="navigation" onClick={() => moveTo("decode")}>Decode the IDs</button> : null}
        </div>
      </> : null}

      {stage === "decode" && encoding ? <>
        <DecodedText encoding={encoding} />
        <div className="tokeniser-lesson__actions">
          <button type="button" className="button" data-no-explain="navigation" onClick={() => moveTo("encode")}>Back</button>
          <button type="button" className="button button--primary" data-no-explain="navigation" onClick={() => moveTo("practice", 0)}>Try different practice text</button>
        </div>
      </> : null}
    </div>
    <RunTrainingByHand stage="tokens" />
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
