import { useState } from "react";
import { LayerIcon } from "@/components/Glyph";
import { CATEGORIES, LAYERS, PALETTE } from "@/core/layers";
import type { Category } from "@/core/kit";
import type { LayerType } from "@/core/types";

export const DRAG_TYPE = "application/edl-layer";
/** How many layers of a kind to list before the rest is asked for. */
const FIRST = 8;

export function Palette({ where, onCancel, onAdd }: { where: string; onCancel: (() => void) | null; onAdd: (type: LayerType) => void }) {
  const [query, setQuery] = useState("");
  const [opened, setOpened] = useState<Category[]>([]);
  const q = query.trim().toLowerCase();
  const groups = PALETTE.map((g) => ({
    ...g,
    types: g.types.filter((t) => !q || `${LAYERS[t].label} ${t} ${LAYERS[t].what}`.toLowerCase().includes(q)),
  })).filter((g) => g.types.length);
  /** Hiding only one or two would not be worth a button. */
  const short = (g: (typeof groups)[number]) => !q && !opened.includes(g.category) && g.types.length > FIRST + 2;

  return (
    <>
      <div className="panel-head">
        <h2>Add a layer</h2>
        <p className={onCancel ? "where is-target" : "where"} aria-live="polite">
          {where}
          {onCancel && (
            <button type="button" className="link" onClick={onCancel}>
              Cancel
            </button>
          )}
        </p>
        <input
          type="search"
          className="field"
          placeholder="Search layers"
          aria-label="Search layers"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && groups.length) onAdd(groups[0].types[0]);
          }}
        />
      </div>
      <div className="panel-scroll">
        {groups.map((g) => (
          <section key={g.category} className="palette-group" data-kind={g.category}>
            <h3>{CATEGORIES[g.category]}</h3>
            <div className="palette-grid">
              {(short(g) ? g.types.slice(0, FIRST) : g.types).map((t) => (
                <button
                  key={t}
                  type="button"
                  className="palette-item"
                  title={LAYERS[t].what}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(DRAG_TYPE, t);
                    e.dataTransfer.effectAllowed = "copy";
                  }}
                  onClick={() => onAdd(t)}
                >
                  <LayerIcon type={t} size={26} />
                  <span>{LAYERS[t].label}</span>
                </button>
              ))}
            </div>
            {short(g) && (
              <button type="button" className="palette-more" onClick={() => setOpened([...opened, g.category])}>
                Show {g.types.length - FIRST} more
              </button>
            )}
          </section>
        ))}
        {!groups.length && <p className="empty">No layer matches “{query}”.</p>}
      </div>
    </>
  );
}
