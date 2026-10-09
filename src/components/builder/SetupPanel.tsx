import { useRef, useState } from "react";
import { DATASET_IDS, describeTable, parseCsv, resolveData, type Table } from "@/core/datasets";
import type { Analysis } from "@/core/graph";
import { LAYERS, fmt } from "@/core/layers";
import { cleanData } from "@/core/project";
import type { DataConfig, DatasetId, OptimizerId, Project, TrainConfig } from "@/core/types";
import { NumberField } from "./NumberField";
import type { Edit } from "./useProject";

const RATES = [0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.01, 0.03, 0.1];

export function SetupPanel({ project, analysis, edit }: { project: Project; analysis: Analysis; edit: Edit }) {
  const { data, training } = project;
  const d = resolveData(data);
  const file = useRef<HTMLInputElement>(null);
  const [table, setTable] = useState<Table | null>(null);
  const [problem, setProblem] = useState("");

  const setData = (next: DataConfig) => edit((p) => ({ ...p, data: cleanData(next) }));
  const setTraining = (patch: Partial<TrainConfig>) => edit((p) => ({ ...p, training: { ...p.training, ...patch } }), `training:${Object.keys(patch)[0]}`);

  const applyTable = (t: Table, label?: string) => {
    try {
      setData(describeTable(t, label));
      setProblem("");
    } catch (e) {
      setProblem(e instanceof Error ? e.message : "That file could not be read.");
    }
  };

  return (
    <div className="panel-scroll">
      <section>
        <h3>Data</h3>
        <select className="field" aria-label="Dataset" value={data.id} onChange={(e) => setData({ id: e.target.value as DatasetId })}>
          {DATASET_IDS.map((id) => (
            <option key={id} value={id}>
              {resolveData({ id }).name}
            </option>
          ))}
        </select>
        <p className="hint">{d.blurb}</p>
        <dl className="facts">
          <div>
            <dt>Each example</dt>
            <dd>{fmt(d.input.shape)}</dd>
          </div>
          <div>
            <dt>{d.task === "write" ? "Different characters" : d.task === "play" ? "Moves" : "Classes"}</dt>
            <dd>{d.task === "write" ? d.vocab : d.classNames.length}</dd>
          </div>
        </dl>

        {data.id === "csv" && (
          <>
            <button type="button" className="btn" onClick={() => file.current?.click()}>
              Choose a CSV file
            </button>
            <input
              ref={file}
              type="file"
              accept=".csv,.tsv,text/csv"
              hidden
              onChange={async (e) => {
                const chosen = e.target.files?.[0];
                e.target.value = "";
                if (!chosen) return;
                try {
                  const t = parseCsv(await chosen.text());
                  setTable(t);
                  applyTable(t);
                } catch (err) {
                  setProblem(err instanceof Error ? err.message : "That file could not be read.");
                }
              }}
            />
            {table && (
              <div className="setting">
                <label htmlFor="label-column">Predict this column</label>
                <select id="label-column" className="field" value={data.labelColumn} onChange={(e) => applyTable(table, e.target.value)}>
                  {table.header.map((h) => (
                    <option key={h}>{h}</option>
                  ))}
                </select>
              </div>
            )}
            {problem && <p className="hint is-bad">{problem}</p>}
          </>
        )}

        {data.id === "text" && (
          <div className="setting">
            <label htmlFor="window">Reading window</label>
            <NumberField id="window" value={data.size ?? 64} min={8} max={256} step={8} onChange={(size) => setData({ ...data, size: Math.round(size) })} />
            <p className="hint">How many letters it sees at once.</p>
          </div>
        )}

        {(data.id === "images" || data.id === "boxes") && (
          <>
            <div className="setting">
              <label htmlFor="image-size">Resize to (pixels)</label>
              <NumberField id="image-size" value={d.input.shape[1]} min={8} max={256} step={8} onChange={(size) => setData({ ...data, size })} />
            </div>
            <div className="setting">
              <label htmlFor="image-color">Color</label>
              <input id="image-color" type="checkbox" role="switch" className="switch" checked={data.channels !== 1} onChange={(e) => setData({ ...data, channels: e.target.checked ? 3 : 1 })} />
            </div>
            <div className="setting stacked">
              <label htmlFor="image-classes">{data.id === "boxes" ? "Objects to find, in the order of your labels" : "Class folders, separated by commas"}</label>
              <input
                key={d.classNames.join()}
                id="image-classes"
                className="field"
                defaultValue={d.classNames.join(", ")}
                onBlur={(e) => {
                  const names = e.target.value.split(",").map((s) => s.trim()).filter(Boolean);
                  if (names.length >= (data.id === "boxes" ? 1 : 2)) setData({ ...data, classNames: names });
                  else e.target.value = d.classNames.join(", ");
                }}
              />
            </div>
          </>
        )}
        {d.note && <p className="callout">{d.note}</p>}
      </section>

      <section>
        <h3>Training</h3>
        <p className="hint">Used by the code when you train in Colab.</p>
        <div className="setting">
          <label htmlFor="epochs">Epochs</label>
          <NumberField id="epochs" value={training.epochs} min={1} max={500} onChange={(epochs) => setTraining({ epochs: Math.round(epochs) })} />
          <p className="hint">{d.task === "play" ? "One epoch is 200 moves in each of 32 games." : "How many times it sees all the data."}</p>
        </div>
        <div className="setting">
          <label htmlFor="batch">Batch size</label>
          <select id="batch" className="field" value={training.batchSize} onChange={(e) => setTraining({ batchSize: Number(e.target.value) })}>
            {[...new Set([8, 16, 32, 64, 128, 256, training.batchSize])].sort((a, b) => a - b).map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
          <p className="hint">Examples looked at before each adjustment.</p>
        </div>
        <div className="setting">
          <label htmlFor="rate">Learning rate</label>
          <select id="rate" className="field" value={training.lr} onChange={(e) => setTraining({ lr: Number(e.target.value) })}>
            {[...new Set([...RATES, training.lr])].sort((a, b) => a - b).map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
          <p className="hint">Size of each adjustment. Too big and it never settles.</p>
        </div>
        <div className="setting">
          <label htmlFor="optimizer">Optimizer</label>
          <select id="optimizer" className="field" value={training.optimizer} onChange={(e) => setTraining({ optimizer: e.target.value as OptimizerId })}>
            <option value="adam">Adam</option>
            <option value="sgd">SGD + momentum</option>
            <option value="rmsprop">RMSprop</option>
          </select>
          <p className="hint">Adam is a safe first choice.</p>
        </div>
      </section>

      <Weights project={project} analysis={analysis} />
    </div>
  );
}

/** Where the weights are. A long bar is the first place to slim down. */
function Weights({ project, analysis }: { project: Project; analysis: Analysis }) {
  const rows = project.nodes
    .map((n) => ({ n, w: analysis.info.get(n.id)!.used ? analysis.info.get(n.id)!.params : 0 }))
    .filter((r) => r.w > 0)
    .sort((a, b) => b.w - a.w)
    .slice(0, 6);
  if (!rows.length) return null;
  return (
    <section>
      <h3>Where the weights are</h3>
      <ul className="weights">
        {rows.map(({ n, w }) => (
          <li key={n.id}>
            <span>{LAYERS[n.type].label}</span>
            <span className="weight-bar" style={{ width: `${Math.max(1, (100 * w) / rows[0].w)}%` }} />
            <span className="weight-count">{w.toLocaleString("en-US")}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
