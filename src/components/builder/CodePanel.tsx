import { useEffect, useMemo, useRef, useState } from "react";
import { generate, toNotebook, type Framework } from "@/core/codegen";
import type { Analysis } from "@/core/graph";
import { fileStem } from "@/core/project";
import type { Project } from "@/core/types";
import { copy, download } from "./files";

const TOKEN = /("""[\s\S]*?"""|f?"(?:\\.|[^"\\])*")|(#.*$)|\b(import|from|as|def|class|return|for|in|if|else|not|with|and|or|while|continue|lambda|True|False|None)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/g;

function paint(text: string) {
  const parts: Array<{ text: string; kind?: string }> = [];
  let at = 0;
  for (const m of text.matchAll(TOKEN)) {
    if (m.index > at) parts.push({ text: text.slice(at, m.index) });
    parts.push({ text: m[0], kind: m[1] ? "str" : m[2] ? "com" : m[3] ? "key" : "num" });
    at = m.index + m[0].length;
  }
  parts.push({ text: text.slice(at) });
  return parts.map((p, i) => (p.kind ? <span key={i} className={`t-${p.kind}`}>{p.text}</span> : p.text));
}

export function CodePanel({ project, analysis, selected, onSelect, onColab }: { project: Project; analysis: Analysis; selected: string | null; onSelect: (id: string) => void; onColab: () => void }) {
  const [framework, setFramework] = useState<Framework>("pytorch");
  const [copied, setCopied] = useState(false);
  const code = useRef<HTMLPreElement>(null);
  const g = useMemo(() => generate(project, framework, analysis), [project, framework, analysis]);
  const stem = fileStem(project.name);

  useEffect(() => {
    if (selected) code.current?.querySelector(".is-lit")?.scrollIntoView({ block: "nearest" });
  }, [selected, framework]);

  return (
    <div className="code-panel">
      <div className="code-bar">
        <div className="tabs small" role="tablist" aria-label="Framework">
          {(["pytorch", "keras"] as const).map((f) => (
            <button key={f} type="button" role="tab" aria-selected={framework === f} onClick={() => setFramework(f)}>
              {f === "pytorch" ? "PyTorch" : "Keras"}
            </button>
          ))}
        </div>
        {g.ok && (
          <div className="row">
            <button
              type="button"
              className="btn small"
              onClick={async () => {
                setCopied(await copy(g.code));
                setTimeout(() => setCopied(false), 1500);
              }}
            >
              {copied ? "Copied" : "Copy"}
            </button>
            <button type="button" className="btn small" onClick={() => download(`${stem}.py`, g.code, "text/x-python")}>
              .py
            </button>
            <button type="button" className="btn small" onClick={() => download(`${stem}.ipynb`, JSON.stringify(toNotebook(project, g.sections), null, 1), "application/x-ipynb+json")}>
              .ipynb
            </button>
          </div>
        )}
      </div>
      {g.ok ? (
        <>
          <pre ref={code} tabIndex={0} aria-label="Generated code">
            {g.lines.map((l, i) => (
              <div key={i} className={l.node ? (l.node === selected ? "line is-linked is-lit" : "line is-linked") : "line"} onClick={l.node ? () => onSelect(l.node!) : undefined}>
                {l.text ? paint(l.text) : " "}
              </div>
            ))}
          </pre>
          <p className="hint code-foot">
            Click a layer to find its lines, or a line to find its layer.{" "}
            <button type="button" className="link" onClick={onColab}>
              Train this in Colab
            </button>
          </p>
        </>
      ) : (
        <div className="empty">
          <p>
            <strong>The code appears once the network is complete.</strong>
          </p>
          <p>{g.error}</p>
        </div>
      )}
    </div>
  );
}
