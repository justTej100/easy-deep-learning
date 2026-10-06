import { useMemo, useRef, useState } from "react";
import { NetworkFinder } from "@/components/NetworkFinder";
import { NetworkSketch } from "@/components/NetworkSketch";
import { DATASET_IDS, resolveData } from "@/core/datasets";
import { listed } from "@/core/groups";
import { RECIPE_WORDS, buildChain, parseRecipe, toRecipe } from "@/core/recipe";
import { readProject } from "@/core/project";
import { SHOWCASE, STARTERS } from "@/core/templates";
import type { DatasetId, Project } from "@/core/types";
import { Modal } from "./Modal";

export function StartDialog({ project, onOpen, onClose }: { project: Project; onOpen: (p: Project, notice: string) => void; onClose: () => void }) {
  const [data, setData] = useState<DatasetId>(project.data.id);
  const [text, setText] = useState(() => toRecipe(project) ?? "conv 16 > relu > pool > dense 64 > relu");
  const [problem, setProblem] = useState("");
  const file = useRef<HTMLInputElement>(null);
  const starters = useMemo(() => STARTERS.map((t) => ({ ...t, project: t.build() })), []);
  const famous = useMemo(() => SHOWCASE.map(listed), []);
  const recipe = useMemo(() => parseRecipe(text), [text]);
  const preview = useMemo(
    () => buildChain(recipe.layers, { name: "My network", data: data === project.data.id ? project.data : { id: data }, goal: recipe.goal }),
    [recipe, data, project.data],
  );

  return (
    <Modal title="New network" onClose={onClose} wide>
      <section>
        <h3>Type it</h3>
        <p className="hint">List the layers in order. Missing pieces like Flatten are added for you.</p>
        <div className="recipe-row">
          <input
            className="field mono"
            aria-label="Layers in order"
            value={text}
            spellCheck={false}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && recipe.layers.length) onOpen(preview, "Built from your list.");
            }}
          />
          <select className="field" aria-label="Data" value={data} onChange={(e) => setData(e.target.value as DatasetId)}>
            {DATASET_IDS.map((id) => (
              <option key={id} value={id}>
                {resolveData({ id }).name}
              </option>
            ))}
          </select>
          <button type="button" className="btn primary" disabled={!recipe.layers.length} onClick={() => onOpen(preview, "Built from your list.")}>
            Build
          </button>
        </div>
        {recipe.unknown.length > 0 && (
          <p className="hint is-bad">
            Skipping {recipe.unknown.map((w) => `“${w}”`).join(", ")}. Words that work: {RECIPE_WORDS.join(", ")}.
          </p>
        )}
        <div className="recipe-preview">
          <NetworkSketch project={preview} label="Preview of the network you typed" />
        </div>
      </section>

      <section>
        <h3>Or start from one that works</h3>
        <div className="cards">
          {starters.map((t) => (
            <button key={t.id} type="button" className="card" onClick={() => onOpen(t.project, `Opened ${t.project.name}.`)}>
              <NetworkSketch project={t.project} label="" />
              <strong>{t.name}</strong>
              <span>{t.blurb}</span>
            </button>
          ))}
        </div>
      </section>

      <section>
        <h3>Or open a saved file</h3>
        <button type="button" className="btn" onClick={() => file.current?.click()}>
          Choose a project file
        </button>
        <input
          ref={file}
          type="file"
          accept=".json,application/json"
          hidden
          onChange={async (e) => {
            const chosen = e.target.files?.[0];
            e.target.value = "";
            if (!chosen) return;
            try {
              onOpen(readProject(JSON.parse(await chosen.text())), `Opened ${chosen.name}.`);
            } catch (err) {
              setProblem(err instanceof SyntaxError ? "That file is not a project saved from here." : err instanceof Error ? err.message : "That file could not be opened.");
            }
          }}
        />
        {problem && <p className="hint is-bad">{problem}</p>}
      </section>

      <section>
        <h3>Or open a famous network</h3>
        <NetworkFinder
          networks={famous}
          onOpen={(id) => {
            const t = SHOWCASE.find((s) => s.id === id)!;
            onOpen(t.build(), `Opened ${t.name}.`);
          }}
        />
      </section>
    </Modal>
  );
}
