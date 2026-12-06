/** Text cut into single characters, as a character tokeniser cuts it, a space shown as a box with “space” under it. */
export function Characters({ text }: { text: string }) {
  const characters = [...text];
  return <figure className="course-widget">
    <ol className="course-characters" aria-label={`“${text}” cut into ${characters.length} characters`}>
      {characters.map((character, index) => <li key={index} className="course-characters__piece" data-space={character === " " ? "true" : undefined}>
        <span className="course-characters__text">{character === " " ? " " : character}</span>
        {character === " " && <span className="course-characters__name">space</span>}
      </li>)}
    </ol>
    <figcaption className="course-widget__note">One box per character, in order. Drawn here from the text itself: this is how a character tokeniser cuts it.</figcaption>
  </figure>;
}
