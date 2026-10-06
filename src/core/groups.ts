import type { About } from "./famous";
import type { Template } from "./templates";

/** The famous networks by what they do, for the lists people browse. */
export const GROUPS = [
  { id: "see", title: "See", text: "Name what is in a picture." },
  { id: "find", title: "Find objects", text: "Draw a box around everything they know." },
  { id: "make", title: "Make and repair pictures", text: "Clean up, sharpen or redraw a picture." },
  { id: "words", title: "Pictures and words", text: "Learn from both at once." },
  { id: "text", title: "Read and write", text: "From the LSTM to today's chat models." },
  { id: "signals", title: "Sounds and signals", text: "Speech, sensors and forecasts." },
  { id: "act", title: "Act and plan", text: "Robots, games and reinforcement learning." },
  { id: "numbers", title: "Tables and points", text: "Rows of numbers, points and physics." },
] as const;

export type GroupId = (typeof GROUPS)[number]["id"];
export type Listed = { id: string; page: string; name: string; year: number; blurb: string; group: GroupId };

/** Made to act, whatever small data stands in for a robot or a game here. */
const ACTORS = new Set<string>([]);

const BY_DATA: Record<string, GroupId> = { text: "text", reviews: "text", waves: "signals", spiral: "numbers", circles: "numbers", csv: "numbers", shapes: "find", boxes: "find" };

export function listed(t: Template & { about: About; page: string }): Listed {
  const { nodes, data } = t.build();
  const goal = nodes.find((n) => n.type === "Output")?.params.goal;
  const group: GroupId = ACTORS.has(t.page)
    ? "act"
    : goal === "rebuild"
      ? "make"
      : nodes.some((n) => n.type === "Match")
        ? "words"
        : (BY_DATA[data.id] ?? "see");
  return { id: t.id, page: t.page, name: t.name, year: t.about.year, blurb: t.blurb, group };
}
