import { formatBytes, formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import { visibleText } from "../../components/TokenStrip";
import type { ShardsStage } from "./pipelineTypes";

export function PipelineShards({ stage }: { stage: ShardsStage }) {
  if (!stage.encodings.length) return <p>No token shards have been saved. The lab writes them when it needs the encoded text.</p>;
  return stage.encodings.map(({ tokeniser_id, location_id, location_name, connected, dtype, splits, example }) => (
    <section key={tokeniser_id + (location_id ?? "local")} className="pipeline__sample" aria-label={"Shards from " + tokeniser_id}>
      <h4>Tokeniser <code>{tokeniser_id}</code></h4>
      {location_name && <p>Token files on <strong>{location_name}</strong>. {connected === false &&
        "The saved files are unavailable. These counts come from the last completed encoding. Reconnect the original drive to read the files."}</p>}
      <p>Each shard is one file of token IDs that Train can reopen to read example windows. Each ID takes {dtype === "uint16" ? "two" : "four"} bytes and is stored as <code>{dtype}</code>, least significant byte first.</p>
      <ul>
        {Object.entries(splits).map(([split, counts]) => (
          <li key={split}>{split} · Tokens <span className="num">{formatCount(counts.tokens)}</span> · Shards <span className="num">{formatCount(counts.shards)}</span> · <span className="num">{formatBytes(counts.bytes)}</span></li>
        ))}
      </ul>
      {example?.ids.length ? (
        <>
          {example.texts === null ? <p>The tokeniser is unavailable. The bytes and ids can still be read.</p> : null}
          <p className="section__note">These are the first {formatCount(example.ids.length)} IDs read from this file. Each row shows the stored bytes in hexadecimal, the number they represent, and the piece named by that ID in this tokeniser when available.</p>
          <TableScroll label={`Stored bytes in ${example.file}`}><table className="data-table pipeline__bytes">
            <caption>Start of <code>{example.file}</code></caption>
            <thead><tr><th scope="col">Bytes (hex)</th><th scope="col">Token id</th><th scope="col">Token text</th></tr></thead>
            <tbody>{example.ids.map((id, i) => (
              <tr key={i}><td><code>{example.bytes[i]}</code></td><td className="num">{id}</td>
                <td>{example.texts === null ? "Unavailable" : <code>{visibleText(example.texts[i]!)}</code>}</td>
              </tr>
            ))}</tbody>
          </table></TableScroll>
          {example.texts ? <p className="section__note">In token text, ␣ marks a space, ↵ a line break and ⇥ a tab.</p> : null}
        </>
      ) : <p>No shard bytes are available to inspect.</p>}
    </section>
  ));
}
