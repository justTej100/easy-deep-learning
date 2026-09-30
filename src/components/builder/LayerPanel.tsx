import { LayerIcon } from "@/components/Glyph";
import { Inside } from "@/components/Inside";
import { describe } from "@/components/words";
import { applyFix, branchCandidates, connect, removeEdge, removeNodes, setParams, sourcesOf, type Analysis } from "@/core/graph";
import { CATEGORIES, LAYERS, fmt, type Fix } from "@/core/layers";
import { insideOf } from "@/core/inside";
import type { NetNode, Project } from "@/core/types";
import { NumberField } from "./NumberField";
import type { Edit } from "./useProject";

type Props = { project: Project; analysis: Analysis; node: NetNode; nameOf: (id: string) => string; edit: Edit; onDuplicate: () => void; onSetup: () => void };

export function LayerPanel({ project, analysis, node, nameOf, edit, onDuplicate, onSetup }: Props) {
  const def = LAYERS[node.type];
  const info = analysis.info.get(node.id)!;
  const candidates = branchCandidates(project, analysis, node.id);
  const branches = def.multi ? sourcesOf(project, node.id) : [];
  const fixed = node.type === "Input" || node.type === "Output";
  const width = info.out && info.ins[0]?.shape.length === 2 ? info.ins[0].shape[1] : 0;
  const remembers = width ? def.state?.(width, node.params) : undefined;
  const inside = insideOf(node.type, node.params, !info.out || !info.ins[0] || fmt(info.out.shape) === fmt(info.ins[0].shape));
  const fix = (f: Fix) => edit((p) => applyFix(p, node.id, f));

  return (
    <div className="panel-scroll layer-panel" data-kind={def.category}>
      <header className="layer-head">
        <LayerIcon type={node.type} size={44} />
        <div>
          <p className="kind">{CATEGORIES[def.category]}</p>
          <h2>{nameOf(node.id)}</h2>
        </div>
      </header>

      {info.error && !info.waiting && (
        <div className="callout is-bad" role="status">
          <p>{info.error}</p>
          {info.fix && (
            <button type="button" className="btn small" onClick={() => fix(info.fix!)}>
              {info.fix.label}
            </button>
          )}
        </div>
      )}
      {info.waiting && <div className="callout">{info.error}</div>}
      {info.warning && !info.error && <div className="callout">{info.warning}</div>}

      {info.out && (
        <dl className="facts">
          {node.type !== "Input" && (
            <div>
              <dt>In</dt>
              <dd>{info.ins.map(describe).join(" + ")}</dd>
            </div>
          )}
          <div>
            <dt>Out</dt>
            <dd>{describe(info.out)}</dd>
          </div>
          <div>
            <dt>Weights</dt>
            <dd>{info.params ? info.params.toLocaleString("en-US") : "None"}</dd>
          </div>
        </dl>
      )}

      {remembers && (
        <p className="hint">
          {"fixed" in remembers
            ? `To write long texts it has to remember ${Math.round(remembers.fixed).toLocaleString("en-US")} numbers in total. That never grows.`
            : `To write long texts it has to remember ${remembers.perStep.toLocaleString("en-US")} numbers per step: ${(remembers.perStep * info.ins[0].shape[0]).toLocaleString("en-US")} after ${info.ins[0].shape[0]} steps, and rising.`}
        </p>
      )}

      {def.fields.length > 0 && (
        <section>
          <h3>Settings</h3>
          {def.fields.map((f) => {
            const id = `${node.id}-${f.key}`;
            const value = node.params[f.key];
            const set = (v: number | string | boolean) => edit((p) => setParams(p, node.id, { [f.key]: v }), `param:${id}`);
            return (
              <div key={id} className="setting">
                <label htmlFor={id}>{f.label}</label>
                {f.kind === "number" && <NumberField id={id} value={Number(value)} min={f.min} max={f.max} step={f.step} onChange={set} />}
                {f.kind === "toggle" && <input id={id} type="checkbox" className="switch" role="switch" checked={Boolean(value)} onChange={(e) => set(e.target.checked)} />}
                {f.kind === "select" && (
                  <select id={id} className="field" value={String(value)} onChange={(e) => set(e.target.value)}>
                    {f.options.map((o) => (
                      <option key={o.value} value={o.value}>
                        {o.label}
                      </option>
                    ))}
                  </select>
                )}
                <p className="hint">{f.help}</p>
              </div>
            );
          })}
        </section>
      )}

      {node.type === "Input" && (
        <button type="button" className="btn" onClick={onSetup}>
          Choose the data
        </button>
      )}

      {def.multi && (
        <section>
          <h3>Branches</h3>
          <ul className="branches">
            {branches.map((id) => (
              <li key={id}>
                <span>{nameOf(id)}</span>
                {branches.length > 1 && (
                  <button type="button" className="link" onClick={() => edit((p) => removeEdge(p, `${id}~${node.id}`))}>
                    Disconnect
                  </button>
                )}
              </li>
            ))}
          </ul>
          {candidates.length > 0 ? (
            <>
              <p className="hint">Connect from an earlier layer that fits:</p>
              <div className="chips">
                {candidates.map((id) => (
                  <button key={id} type="button" className="chip" onClick={() => edit((p) => connect(p, id, node.id))}>
                    {nameOf(id)} <small>{fmt(analysis.info.get(id)!.out!.shape)}</small>
                  </button>
                ))}
              </div>
            </>
          ) : (
            branches.length < 2 && <p className="hint">No earlier layer has a matching shape yet. Give one the same output size as this branch.</p>
          )}
        </section>
      )}

      <section className="lesson">
        <h3>What it does</h3>
        <p>{def.what}</p>
        <h3>Why use it</h3>
        <p>{def.why}</p>
        <h3>Think of it as</h3>
        <p>{def.analogy}</p>
      </section>

      {inside && (
        <section>
          <h3>What is inside</h3>
          <Inside flow={inside} />
        </section>
      )}

      {!fixed && (
        <div className="row">
          <button type="button" className="btn" onClick={onDuplicate}>
            Duplicate
          </button>
          <button type="button" className="btn danger" onClick={() => edit((p) => removeNodes(p, [node.id]))}>
            Remove
          </button>
        </div>
      )}
    </div>
  );
}
