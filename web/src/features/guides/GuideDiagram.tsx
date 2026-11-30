import { useEffect, useId, useState } from "react";
import { Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";

// These guides use word-and-arrow flowcharts. Reject author-supplied settings, links,
// embedded assets and HTML before Mermaid creates any scratch DOM elements.
function localFlowchart(text: string): boolean {
  return /^(?:flowchart|graph)\s+(?:TD|TB|BT|LR|RL)\s*$/i.test(text.split("\n")[0] ?? "")
    && !/%%\s*\{|@\s*\{|\b(?:click|style|classDef|linkStyle)\s+\w|(?:https?:|data:|fa:|url\s*\(|<\/?[a-z])/i.test(text);
}

const tokens = ["--surface-panel", "--surface-selected", "--ink-1", "--line-control", "--font-sans"] as const;

function diagramTheme(): string {
  const style = getComputedStyle(document.documentElement);
  return JSON.stringify(tokens.map(token => style.getPropertyValue(token).trim()));
}

// Mermaid's configuration is shared, so each picture applies its own palette
// immediately before drawing. This also serialises pictures in the same guide.
let lastRender = Promise.resolve();

interface DiagramImage {
  src: string;
  width: number;
  height: number;
}

function draw(text: string, id: string, theme: string): Promise<DiagramImage> {
  const result = lastRender.then(async () => {
    const { default: mermaid } = await import("mermaid");
    const [background, primaryColor, primaryTextColor, primaryBorderColor, fontFamily] = JSON.parse(theme) as string[];
    mermaid.initialize({
      startOnLoad: false, securityLevel: "strict", suppressErrorRendering: true,
      htmlLabels: false, layout: "dagre", look: "classic", theme: "base", fontFamily,
      themeVariables: {
        background, primaryColor, primaryTextColor, primaryBorderColor,
        lineColor: primaryTextColor, textColor: primaryTextColor,
      },
    });
    const { svg } = await mermaid.render(id, text);
    const bounds = /viewBox="([^"]+)"/.exec(svg)?.[1]?.trim().split(/\s+/).map(Number);
    const width = Math.ceil(bounds?.[2] ?? 0);
    const height = Math.ceil(bounds?.[3] ?? 0);
    if (!(width > 0 && height > 0 && Number.isFinite(width) && Number.isFinite(height))) throw new Error("Missing diagram bounds");
    // The result stays in an image context, with no interactive SVG or HTML in the page.
    return { src: `data:image/svg+xml,${encodeURIComponent(svg)}`, width, height };
  });
  lastRender = result.then(() => undefined, () => undefined);
  return result;
}

export function GuideDiagram({ text }: { text: string }) {
  const id = useId().replace(/[^a-z\d-]/gi, "");
  const allowed = localFlowchart(text);
  const [theme, setTheme] = useState(diagramTheme);
  const [result, setResult] = useState<{ key: string; image: DiagramImage | null }>();
  const key = `${theme}\n${text}`;
  useEffect(() => {
    if (!allowed) return;
    const root = document.documentElement;
    const media = window.matchMedia?.("(prefers-color-scheme: dark)");
    const refresh = () => setTheme(diagramTheme());
    const observer = new MutationObserver(refresh);
    observer.observe(root, { attributeFilter: ["data-theme"] });
    media?.addEventListener("change", refresh);
    return () => {
      observer.disconnect();
      media?.removeEventListener("change", refresh);
    };
  }, [allowed]);
  useEffect(() => {
    if (!allowed) return;
    let current = true;
    void draw(text, `guide-diagram-${id}`, theme).then(
      image => { if (current) setResult({ key, image }); },
      () => { if (current) setResult({ key, image: null }); },
    );
    return () => { current = false; };
  }, [allowed, id, key, text, theme]);
  const shown = result?.key === key ? result : undefined;
  const title = /^\s*accTitle:\s*(.+)$/im.exec(text)?.[1]?.trim() || "Concept flowchart";
  const description = /^\s*accDescr:\s*(.+)$/im.exec(text)?.[1]?.trim();

  return <figure className="guide-diagram">
    {!allowed || shown?.image === null ? <p role="status">Diagram unavailable</p>
      : shown?.image ? <TableScroll label={title}>
        <img src={shown.image.src} alt={title} width={shown.image.width} height={shown.image.height} />
      </TableScroll>
        : <Loading label="Drawing the diagram" />}
    {description && <figcaption>{description}</figcaption>}
    <details open={!allowed || shown?.image === null ? true : undefined}>
      <summary>Diagram source</summary>
      <pre tabIndex={0}><code>{text}</code></pre>
    </details>
  </figure>;
}
