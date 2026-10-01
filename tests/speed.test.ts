import { describe, expect, it } from "vitest";
import { generate, toNotebook } from "@/core/codegen";
import { analyze, layout, makeEdge, makeNode } from "@/core/graph";
import { MAX_NODES, readHash, readProject, shareHash } from "@/core/project";
import { TEMPLATES } from "@/core/templates";
import type { Project } from "@/core/types";

/**
 * The builder re-checks the whole network on every keystroke, so this has to
 * stay fast. Limits are in units of a fixed piece of work timed on the same
 * machine, which keeps them fair on a slow CI runner. They sit well above
 * normal, so a failure means something got several times slower.
 */
function median(run: () => unknown, times = 9) {
  run(); // warm up
  const took = Array.from({ length: times }, () => {
    const start = performance.now();
    run();
    return performance.now() - start;
  });
  return took.sort((a, b) => a - b)[Math.floor(times / 2)];
}

/** About 10 ms on a current laptop. */
const unit = () => {
  const m = new Map<string, number>();
  for (let i = 0; i < 60_000; i++) m.set(`k${i % 5000}`, (m.get(`k${(i * 7) % 5000}`) ?? 0) + i);
  return m.size;
};

const within = (run: () => unknown, units: number) => {
  const cost = median(run) / median(unit);
  expect(cost, `took ${cost.toFixed(2)} units, limit ${units}`).toBeLessThan(units);
};

/** The largest project allowed, with a shortcut around every pair of layers. */
function huge(): Project {
  const body = Array.from({ length: (MAX_NODES - 2) / 2 }, (_, i) => [makeNode("Conv2d", { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 1 }, `c${i}`), makeNode("Add", undefined, `a${i}`)]).flat();
  const nodes = [makeNode("Input", undefined, "input"), makeNode("Conv2d", { filters: 16, kernel: 3, stride: 1, padding: 1, groups: 1 }, "first"), ...body.slice(0, -2), makeNode("GlobalAvgPool", undefined, "pool"), makeNode("Output", undefined, "output")];
  const edges = nodes.slice(1).map((n, i) => makeEdge(nodes[i].id, n.id));
  nodes.forEach((n, i) => n.type === "Add" && edges.push(makeEdge(nodes[i - 2].id, n.id)));
  return { version: 2, name: "Huge", data: { id: "digits" }, training: { optimizer: "adam", lr: 0.002, batchSize: 32, epochs: 8 }, nodes, edges, autoLayout: true };
}

describe("speed", () => {
  const project = huge();
  it("the test network is as large as they get, and valid", () => {
    expect(project.nodes.length).toBeGreaterThan(MAX_NODES - 4);
    expect(analyze(project).problem).toBeNull();
  });
  it("checks the largest network", () => within(() => analyze(project), LIMITS.analyze));
  it("arranges the largest network", () => within(() => layout(project), LIMITS.layout));
  it("writes code for the largest network", () => within(() => generate(project, "pytorch"), LIMITS.generate));
  it("opens a share link to the largest network", () => {
    const link = shareHash(project);
    within(() => readHash(link), LIMITS.open);
  });
  it("builds every template", () => within(() => TEMPLATES.map((t) => t.build()), LIMITS.templates * TEMPLATES.length));
  it("exports every template as a notebook", () => {
    const all = TEMPLATES.map((t) => t.build());
    within(() => all.map((p) => { const g = generate(p, "keras"); return g.ok && JSON.stringify(toNotebook(p, g.sections)); }), LIMITS.notebooks * TEMPLATES.length);
  });
  it("reads a saved project", () => within(() => readProject(JSON.parse(JSON.stringify(project))), LIMITS.open));
});

/** Roughly four times what each took when this was written. The last two are per template. */
const LIMITS = { analyze: 2, layout: 3.5, generate: 3, open: 7, templates: 0.1, notebooks: 0.125 };
