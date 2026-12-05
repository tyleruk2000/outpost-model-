import { useEffect, useRef } from "react";
import { minimalSetup } from "codemirror";
import { python } from "@codemirror/lang-python";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { tags } from "@lezer/highlight";
import { Compartment, EditorState } from "@codemirror/state";
import { Decoration, EditorView, lineNumbers } from "@codemirror/view";
import { ControlHelp, useExplained } from "../../components/ControlHelp";

interface Props {
  /** The registry id that explains the editor (a literal at the call site, for the inventory script). */
  explain: string;
  source: string;
  locked: boolean;
  breakpoints: number[];
  paused: number | undefined;
  onChange: (value: string) => void;
  onBreakpoint: (line: number) => void;
}

const colours = syntaxHighlighting(HighlightStyle.define([
  { tag: tags.keyword, color: "var(--code-keyword)" },
  { tag: tags.string, color: "var(--code-string)" },
  { tag: tags.number, color: "var(--code-number)" },
  { tag: tags.function(tags.variableName), color: "var(--code-name)" },
  { tag: tags.comment, color: "var(--code-comment)" },
]));

export function PythonEditor(props: Props) {
  const holder = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const latest = useRef(props);
  latest.current = props;
  const settings = useRef(new Compartment());
  const { control, help } = useExplained(props.explain);
  const attributes = useRef(control);

  useEffect(() => {
    if (!holder.current) return;
    const instance = new EditorView({
      parent: holder.current,
      doc: latest.current.source,
      extensions: [
        minimalSetup, python(), colours, settings.current.of([]),
        EditorView.contentAttributes.of({ ...attributes.current, "aria-label": "Experiment Python source", spellcheck: "false" }),
        lineNumbers({ domEventHandlers: { mousedown(editor, block, event) {
          if (!(event instanceof MouseEvent) || event.button !== 0 || latest.current.locked) return false;
          latest.current.onBreakpoint(editor.state.doc.lineAt(block.from).number);
          return true;
        } } }),
        EditorView.updateListener.of(update => {
          if (update.docChanged) latest.current.onChange(update.state.doc.toString());
        }),
      ],
    });
    view.current = instance;
    return () => { instance.destroy(); view.current = null; };
  }, []);

  useEffect(() => {
    const editor = view.current;
    if (!editor || editor.state.doc.toString() === props.source) return;
    editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: props.source } });
  }, [props.source]);

  useEffect(() => {
    const editor = view.current;
    if (!editor) return;
    const doc = editor.state.doc;
    const lines = new Set([...props.breakpoints, ...(props.paused ? [props.paused] : [])]);
    const marks = [...lines].filter(line => line >= 1 && line <= doc.lines).map(line => {
      const cls = [props.breakpoints.includes(line) && "coding-break", line === props.paused && "coding-next"]
        .filter(Boolean).join(" ");
      return Decoration.line({ class: cls }).range(doc.line(line).from);
    });
    const effects = [settings.current.reconfigure([
      EditorState.readOnly.of(props.locked), EditorView.editable.of(!props.locked),
      EditorView.decorations.of(Decoration.set(marks, true)),
    ])];
    editor.dispatch({ effects });
    if (props.paused && props.paused <= doc.lines) {
      editor.dispatch({ effects: EditorView.scrollIntoView(doc.line(props.paused).from, { y: "center" }) });
    }
  }, [props.locked, props.breakpoints, props.paused]);
  return <>
    <div className="coding-editor" ref={holder} />
    <ControlHelp {...help} />
  </>;
}
