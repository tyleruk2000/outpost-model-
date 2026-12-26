import { Link } from 'react-router';
import { guideHref } from '../../content/guideSlugs';
import type { Setup } from './chatTuningApi';

const glossary = (anchor: string) => guideHref('docs/glossary.md', anchor);

/**
 * The plain-words opening. The numbers come from the fixed recipe in
 * server/modellab/tuning/chat_lesson_contract.py: LoRA rank 8 on q_proj and v_proj
 * in each of 28 layers, with A (8 × 1024) and B (2048 × 8 for q, 1024 × 8 for v),
 * which is 28 × (8·1024 + 2048·8 + 8·1024 + 1024·8) = 1,146,880 numbers.
 */
export function ChatTuningIntro() {
  return <section className='chat-tuning__intro' aria-label='This lesson in plain words'>
    <p>Qwen3-0.6B is a small chat model already trained by the Qwen team and published on Hugging Face. <Link to={glossary('fine-tuning')}>Fine-tuning</Link> trains an existing model a little further on examples of the behaviour you want: here, answering a question from a supplied passage and citing it, or saying that the passage does not give the answer.</p>
    <p>The model’s own weights stay <Link to={glossary('frozen-weights')}>frozen</Link>. Training changes only an <Link to={glossary('lora-low-rank-adaptation')}>adapter (LoRA)</Link>: small extra matrices added beside two weight matrices (the attention query and value projections) in each of the model’s 28 layers, 1,146,880 numbers in all.</p>
    <p><strong>First:</strong> get the model’s files under “The original training model” below, then check a device, prepare the examples and start training.</p>
  </section>;
}

/** Which parts of one authored example are scored, in the order the chat template writes them (server/modellab/fine_tuning/qwen_preparation.py _render and its labels). */
export function AnswerOnlyLabels({ row }: { row: Setup['fixture']['rows'][number] }) {
  const parts = [
    { role: 'System', marker: '<|im_start|>system', text: 'the instruction', scored: false },
    { role: 'User', marker: '<|im_start|>user', text: `passage ${row.passages.map(p => '[' + p.marker + ']').join(' ')} and the question`, scored: false },
    { role: 'Assistant start', marker: '<|im_start|>assistant', text: 'an empty thinking block', scored: false },
    { role: 'Answer', marker: '<|im_end|>', text: `“${row.reference}” and the end marker`, scored: true },
  ];
  return <figure className='chat-tuning__labels'>
    <ol aria-label='Which parts of this example are scored'>
      {parts.map(part => <li key={part.role} className={part.scored ? 'chat-tuning__label--scored' : undefined}>
        <strong>{part.role}</strong>
        <span>{part.text}</span>
        <code>{part.scored ? part.marker + ' ends it' : part.marker}</code>
        <em>{part.scored ? 'Scored: each token is a target' : 'Not scored: label −100, context only'}</em>
      </li>)}
    </ol>
    <figcaption>The chat template joins the messages of this example into one sequence of tokens, left to right. Every token is read as context, but only the answer tokens and the end marker carry a target label, so only they are scored. Every other position gets the label −100, which marks it as having no target. The boxes are not to scale; Prepare shows the exact tokens.</figcaption>
  </figure>;
}
