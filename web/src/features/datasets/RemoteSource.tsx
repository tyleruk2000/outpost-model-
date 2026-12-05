import { useMutation, useQuery } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import { api } from "../../api/client";
import { formatBytes, formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { Explained } from "../../components/ControlHelp";
import { type AddSource, ColumnField, columnFrom } from "./SourceFields";

interface PublicText {
  id: string; title: string; about: string; url: string; bytes: number; licence: string; needs_download: boolean;
}
interface SizeCheck {
  bytes: number | null; final_url?: string; needs_download: boolean; cap_bytes: number; over_cap: boolean;
  free_bytes: number | null; reserve_bytes: number; pending_bytes: number; fits: boolean | null;
}

export function RemoteSource({ kind, onAdd }: { kind: "public" | "url"; onAdd: AddSource }) {
  const list = useQuery({
    queryKey: ["datasets", "public-texts"], enabled: kind === "public",
    queryFn: ({ signal }) => api.get<PublicText[]>("/api/datasets/public-texts", { signal }),
  });
  const [id, setId] = useState("");
  const [address, setAddress] = useState("");
  const [allowed, setAllowed] = useState(false);
  const allowSize = useId();
  const entry = list.data?.find(item => item.id === id) ?? list.data?.[0];
  const url = kind === "public" ? entry?.url ?? "" : address.trim();
  const check = useMutation({
    // A reconnect must never replay a request to an outside host.
    networkMode: "always", retry: false,
    mutationFn: (address: string) => api.post<SizeCheck>("/api/downloads/check", { url: address }),
  });
  const edit = () => { setAllowed(false); check.reset(); };
  const checked = check.variables === url ? check.data : undefined;
  const needsCheck = kind === "url" || entry?.needs_download;
  const bytes = kind === "public" ? entry?.bytes : checked?.bytes;
  const allowance = checked?.free_bytes;
  const knownLow = checked && allowance != null && allowance - checked.pending_bytes - (bytes ?? 0) <= checked.reserve_bytes;
  const diskLow = checked?.fits === false || (checked?.fits == null && knownLow);
  const mismatch = kind === "public" && checked?.bytes != null && checked.bytes !== entry?.bytes;
  const unknownLimit = checked?.bytes === null && kind === "url" ? checked.cap_bytes : null;
  const invalidLimit = unknownLimit !== null && (!Number.isSafeInteger(unknownLimit) || unknownLimit < 1);
  const blocked = invalidLimit || !url || (needsCheck && !checked) || checked?.over_cap || diskLow || mismatch ||
    (checked && bytes != null && bytes > checked.cap_bytes);
  const needsConsent = checked?.needs_download || entry?.needs_download;
  const ready = !blocked && (!needsConsent || allowed);
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!ready) return;
    const cost = bytes == null ? `up to ${formatCount(checked!.cap_bytes)} bytes` : formatBytes(bytes);
    if (kind === "public" && entry) {
      onAdd({ type: "public", id: entry.id, ...(entry.needs_download ? { confirmed_bytes: entry.bytes } : {}) }, `${entry.title} · ${url} · ${cost}`);
    } else {
      onAdd({ type: "url", url, ...columnFrom(new FormData(event.currentTarget)),
        ...(bytes === 0 ? {} : { confirmed_bytes: bytes ?? "unknown" }),
        ...(unknownLimit === null ? {} : { confirmed_limit_bytes: unknownLimit }) }, `${url} · ${cost}`);
    }
  };
  return <form onSubmit={submit} className="form-panel__form">
    {kind === "url" ? <>
      <Explained id="datasets.source.url">
        {control => <label className="field"><span className="field__label">Web address</span>
          <input {...control} className="field__input" type="url" value={address} maxLength={2000} required
            onChange={event => { setAddress(event.target.value); edit(); }} placeholder="https://" /></label>}
      </Explained>
      <ColumnField />
    </> : <>
      {list.isPending && <Loading label="Loading public texts" />}
      {list.isError && <ErrorState error={list.error} retry={() => void list.refetch()} />}
      {list.data?.length === 0 && <p>No public texts are listed.</p>}
      {entry && <>
        <Explained id="datasets.source.public">
          {control => <label className="field"><span className="field__label">Public text</span>
            <select {...control} className="field__input" value={entry.id} onChange={event => { setId(event.target.value); edit(); }}>
              {list.data?.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
            </select></label>}
        </Explained>
        <p>{entry.about}</p>
        <p className="field__help">Listed size {formatCount(entry.bytes)} bytes. Licence: {entry.licence}.<br />Source: {entry.url}</p>
      </>}
    </>}
    {needsCheck && <>
      <p className="field__help">Check download size asks the host at the address above for the first byte and the file size.</p>
      <Explained action="datasets.source.check_size">
        {control => <button {...control} className="button" type="button" disabled={!url || check.isPending} onClick={() => { setAllowed(false); check.mutate(url); }}>
          {check.isPending ? "Checking size…" : "Check download size"}
        </button>}
      </Explained>
      {check.isError && <ErrorState error={check.error} />}
    </>}
    {checked && <>
      <p>{checked.bytes === null ? "The host did not state a size." : `The host reports ${formatCount(checked.bytes)} bytes.`}
        {" "}Dataset limit {formatBytes(checked.cap_bytes)}.{checked.final_url && checked.final_url !== url && ` The address redirects to ${checked.final_url}.`}</p>
      <p className="field__help">{checked.free_bytes === null ? "Free disk space is unknown." : `${formatBytes(checked.free_bytes)} free on disk.`}
        {" "}{formatBytes(checked.pending_bytes)} already planned. The lab reserves {formatBytes(checked.reserve_bytes)}.</p>
      {invalidLimit && <p role="alert">The browser cannot represent this byte limit exactly. Choose a smaller dataset cap and check the size again.</p>}
      {diskLow && <p role="alert">Too little free disk space after planned downloads and the reserve.</p>}
      {(checked.over_cap || (bytes != null && bytes > checked.cap_bytes)) && <p role="alert">This file exceeds the dataset size limit.</p>}
      {mismatch && <p role="alert">The host's size differs from the catalogue. Choose another public text or check its web address as a separate source.</p>}
      {needsConsent && !blocked && <Explained id="datasets.source.allow_download">
        {control => <>
          <label className="choice"><input {...control} type="checkbox" checked={allowed}
            aria-describedby={`${control["aria-describedby"]} ${allowSize}`}
            onChange={event => setAllowed(event.target.checked)} />Allow this download</label>
          <p className="field__help" id={allowSize}>Size allowed: {bytes == null ? `unknown, up to ${formatCount(checked.cap_bytes)} bytes` : `${formatCount(bytes)} bytes`}.</p>
        </>}
      </Explained>}
    </>}
    <p className="field__help">Make dataset fetches the text from the selected address.</p>
    <Explained action="datasets.source.add_web">
      {control => <button {...control} type="submit" className="button" disabled={!ready}>Add source</button>}
    </Explained>
  </form>;
}
