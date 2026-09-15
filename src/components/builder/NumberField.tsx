import { useState } from "react";

/** Lets people clear and retype; only valid numbers reach the project. */
export function NumberField({ value, min, max, step = 1, onChange, id }: { value: number; min: number; max: number; step?: number; onChange: (v: number) => void; id: string }) {
  const [draft, setDraft] = useState<string | null>(null);
  const typed = draft === null ? value : Number(draft);
  const bad = draft !== null && (draft.trim() === "" || !Number.isFinite(typed) || typed < min || typed > max);
  const nudge = (dir: number) => {
    setDraft(null);
    onChange(Number(Math.min(max, Math.max(min, value + dir * step)).toFixed(6)));
  };
  return (
    <span className="number">
      <span className={`number-box ${bad ? "is-bad" : ""}`}>
        <button type="button" onClick={() => nudge(-1)} disabled={value <= min} aria-label="Less">
          −
        </button>
        <input
          id={id}
          inputMode="decimal"
          value={draft ?? String(value)}
          aria-invalid={bad}
          onChange={(e) => {
            setDraft(e.target.value);
            const v = Number(e.target.value);
            if (e.target.value.trim() !== "" && Number.isFinite(v) && v >= min && v <= max) onChange(v);
          }}
          onBlur={() => setDraft(null)}
          onKeyDown={(e) => {
            if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault();
              nudge(e.key === "ArrowUp" ? 1 : -1);
            }
          }}
        />
        <button type="button" onClick={() => nudge(1)} disabled={value >= max} aria-label="More">
          +
        </button>
      </span>
      {bad && (
        <span className="hint is-bad">
          Use {min} to {max.toLocaleString("en-US")}.
        </span>
      )}
    </span>
  );
}
