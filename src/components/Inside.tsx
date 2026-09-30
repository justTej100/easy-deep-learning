import type { Flow } from "@/core/inside";

/** The steps inside a block, top to bottom, with side-by-side lanes where it splits. */
export function Inside({ flow }: { flow: Flow }) {
  return (
    <ol className="inside">
      {flow.map((part, i) =>
        typeof part === "string" ? (
          <li key={i} className={part.startsWith("Repeat ") ? "inside-note" : ""}>
            {part.startsWith("Repeat ") ? part : <span className="inside-box">{part}</span>}
          </li>
        ) : (
          <li key={i} className="inside-split">
            <div className="inside-lanes">
              {part.lanes.map((lane, j) => (
                <div key={j} className={`inside-lane ${lane.length ? "" : "is-bare"}`}>
                  <span className="inside-drop" />
                  {lane.length ? <Inside flow={lane} /> : <span className="sr-only">Unchanged input</span>}
                  <span className="inside-drop" />
                </div>
              ))}
            </div>
            <span className="inside-join">{part.join}</span>
          </li>
        ),
      )}
    </ol>
  );
}
