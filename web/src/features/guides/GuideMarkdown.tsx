import { useMemo, useState } from "react";
import { Link } from "react-router";
import Markdown, { defaultUrlTransform, type Components } from "react-markdown";
import type { Root } from "mdast";
import remarkGfm from "remark-gfm";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { SourceText, sourceLineCount } from "../../components/SourceCode";
import { TableScroll } from "../../components/TableScroll";
import { GuideDiagram } from "./GuideDiagram";
import { linkGlossary } from "../../content/guideGlossary";
import { collectGuideHeadings } from "../../content/guideHeadings";
import { resolveGuideLink } from "./links";
import "./guides.css";

function GuideCode({ code, language }: { code: string; language: string }) {
  const [message, setMessage] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setMessage("Copied");
    } catch {
      setMessage("Clipboard unavailable. Select the code to copy it.");
    }
  }
  const count = sourceLineCount(code);
  const { control, help } = useExplained("guides.code.copy", "action");
  const content = <div className="guide-code">
    <div className="guide-code__actions">
      {language && <span>{language}</span>}
      <button className="button button--small" type="button" {...control} data-action="guides.code.copy" onClick={() => void copy()}>Copy code</button>
      <span role="status">{message}</span>
    </div>
    <ControlHelp {...help} />
    <pre tabIndex={0} aria-label={language ? `${language} code` : "Code"}><code><SourceText source={code} language={language} /></code></pre>
  </div>;
  if (count < 12) return content;
  return <details className="source-disclosure">
    <summary>{language ? `${language} code` : "Code"} · {count} lines</summary>
    {content}
  </details>;
}

function GuideImage({ src, alt }: { src?: string; alt?: string }) {
  const [failed, setFailed] = useState(false);
  return src && !failed
    ? <img src={src} alt={alt ?? ""} loading="lazy" decoding="async" onError={() => setFailed(true)} />
    : <span className="guide-asset-unavailable">Image unavailable{alt ? ` · ${alt}` : ""}</span>;
}

function components(sourcePath: string): Components {
  const focusableHeading = (level: 1 | 2 | 3 | 4 | 5 | 6): Components["h1"] => {
    const Heading = `h${level}` as const;
    return ({ children, id, className }) => <Heading id={id || undefined} className={className} tabIndex={-1}>{children}</Heading>;
  };
  return {
    h1: focusableHeading(1), h2: focusableHeading(2), h3: focusableHeading(3),
    h4: focusableHeading(4), h5: focusableHeading(5), h6: focusableHeading(6),
    a: ({ href, children, node, "aria-describedby": describedBy }) => {
      // GFM generates same-page footnote targets during the Markdown-to-HTML step.
      const properties = node?.properties;
      if (href?.startsWith("#user-content-fn") && (properties?.dataFootnoteRef === true || properties?.dataFootnoteBackref === true)) {
        const id = typeof properties.id === "string" ? properties.id : undefined;
        const label = typeof properties.ariaLabel === "string" ? properties.ariaLabel : undefined;
        return <a href={href} id={id} aria-label={label} aria-describedby={describedBy}>{children}</a>;
      }
      const link = resolveGuideLink(sourcePath, href);
      if (link.kind === "route") return <Link to={link.href}>{children}</Link>;
      if (link.kind === "api" || link.kind === "external" || link.kind === "asset") return <a href={link.href}>{children}</a>;
      if (link.kind === "unavailable" && link.postOnly) return <span>{children} (use a POST command)</span>;
      return <span title="This link is unavailable in the lab.">{children}</span>;
    },
    img: ({ src, alt }) => {
      const asset = resolveGuideLink(sourcePath, typeof src === "string" ? src : undefined, true);
      return <GuideImage key={asset.kind === "asset" ? asset.href : alt} src={asset.kind === "asset" ? asset.href : undefined} alt={alt} />;
    },
    table: ({ children }) => <TableScroll label="Guide table"><table>{children}</table></TableScroll>,
    pre: ({ node, children }) => {
      const code = node?.children[0];
      if (code?.type !== "element" || code.tagName !== "code") return <pre tabIndex={0}>{children}</pre>;
      const text = code.children[0];
      const source = text?.type === "text" ? text.value.replace(/\n$/, "") : "";
      const classes = code.properties.className;
      const language = Array.isArray(classes) ? String(classes[0] ?? "").replace(/^language-/, "") : "";
      return language === "mermaid" ? <GuideDiagram text={source} /> : <GuideCode code={source} language={language} />;
    },
  };
}

export function GuideMarkdown({ text, sourcePath }: { text: string; sourcePath: string }) {
  const mappedComponents = useMemo(() => components(sourcePath), [sourcePath]);
  function annotate() {
    return (tree: Root) => {
      collectGuideHeadings(tree, true);
      linkGlossary(tree, sourcePath);
    };
  }
  return <div className="guide-markdown">
    <Markdown components={mappedComponents} remarkPlugins={[remarkGfm, annotate]} skipHtml urlTransform={defaultUrlTransform}>
      {text}
    </Markdown>
  </div>;
}
