import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../api/client";
import type { DatasetSearchResult } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";

type Split = "train" | "val";
type Request = { query: string; split: Split; cursor?: NonNullable<DatasetSearchResult["next"]> };
type Results = { request: Request; page: DatasetSearchResult; total: number };

export function DatasetSearch({ id }: { id: string }) {
  const [term, setTerm] = useState("");
  const [split, setSplit] = useState<Split>("train");
  const [results, setResults] = useState<Results | null>(null);
  const search = useMutation({
    networkMode: "always",
    retry: false,
    mutationFn: (request: Request) => api.post<DatasetSearchResult>(`/api/datasets/${encodeURIComponent(id)}/search`, request),
    onSuccess: (page, request) => setResults(previous => ({
      request, page, total: page.count + (request.cursor ? previous?.total ?? 0 : 0),
    })),
  });

  return (
    <section className="section" aria-label="Search the text">
      <h3 className="section__title">Search the text</h3>
      <p className="section__note">Search the saved text for a sequence of characters, ignoring case. Matches can occur inside a word or overlap.</p>
      <form className="dataset-search__form" onSubmit={event => {
        event.preventDefault();
        if (term.trim() && !search.isPending) {
          setResults(null);
          search.mutate({ query: term, split });
        }
      }}>
        <Explained id="datasets.search.query">
          {control => <label className="field"><span className="field__label">Word or phrase</span>
            <input {...control} className="field__input" value={term} maxLength={200} onChange={event => setTerm(event.target.value)} />
          </label>}
        </Explained>
        <Explained id="datasets.search.split">
          {control => <label className="field"><span className="field__label">Search in</span>
            <select {...control} className="field__input" value={split} onChange={event => setSplit(event.target.value as Split)}>
              <option value="train">Training text</option><option value="val">Validation text</option>
            </select>
          </label>}
        </Explained>
        <Explained action="datasets.search.run">
          {control => <button {...control} type="submit" className="button" disabled={!term.trim() || search.isPending}>Search text</button>}
        </Explained>
      </form>
      {search.isPending ? <Loading label="Searching the text" /> : null}
      {search.isError ? <ErrorState error={search.error} retry={() => search.variables && search.mutate(search.variables)} /> : null}
      {results ? <>
        <p role="status">
          {formatCount(results.total)} {results.total === 1 ? "match" : "matches"} for <q>{results.request.query}</q> in
          {" "}{results.request.split === "train" ? "training" : "validation"} text{results.page.next ? " searched so far. More text remains." : ". Search complete."}
        </p>
        {results.page.count > results.page.matches.length ? <p className="section__note">Showing the first {results.page.matches.length} of {formatCount(results.page.count)} matches in this part.</p> : null}
        {results.page.matches.length ? <p className="section__note">Surrounding text can be shorter at the start of a search part or at the edge of a document or split.</p> : null}
        {results.page.matches.length ? (
          <ol className="dataset-search__matches" aria-label="Matching passages">
            {results.page.matches.map((match, index) => (
              <li key={index}>
                <small>{match.document} · {results.page.position_unit === "byte" ? "Byte" : "Character"} {formatCount(match.position + 1)}</small>
                <div>{match.before}<mark>{match.match}</mark>{match.after}</div>
              </li>
            ))}
          </ol>
        ) : results.request.cursor ? <p className="section__note">No matches in this part.</p> : null}
        {results.page.next ? <Explained action="datasets.search.next">
          {control => <button {...control} type="button" className="button" disabled={search.isPending}
            onClick={() => results.page.next && search.mutate({ ...results.request, cursor: results.page.next })}>Search next part</button>}
        </Explained> : null}
      </> : null}
    </section>
  );
}
