export function OtherTokenisers() {
  return (
    <details className="section__note">
      <summary>What other tokenisers do models use?</summary>
      <p>The lab implements Character and byte-based BPE (byte-pair encoding). Other approaches include the four below. The lab has yet to implement them.</p>
      <ul>
        <li><strong>Word-level.</strong> Each known word has its own ID. A common word takes one token, but a new spelling can require an unknown token.</li>
        <li><strong>Byte-level.</strong> Each byte gets one token, so the same 256 byte values can represent any UTF-8 text. A single character can take several tokens. The lab’s BPE starts with those same bytes and can join them.</li>
        <li><strong>WordPiece.</strong> Reads a word from left to right, taking the longest known piece that fits at each position. Familiar pieces can spell new words, though a word it cannot finish can become an unknown token.</li>
        <li><strong>Unigram.</strong> Learns a probability for each piece. When several splits fit the same text, it can choose the most likely sequence of pieces or sample another valid split.</li>
      </ul>
    </details>
  );
}
