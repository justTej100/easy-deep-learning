import { describe, expect, it } from "vitest";
import { DATASET_IDS, describeTable, parseCsv } from "@/core/datasets";
import { analyze, autoFix, branchCandidates, canConnect, connect, insertAfter, insertOnEdge, layout, makeEdge, makeNode, nodeSize, removeNodes, sourcesOf, straight } from "@/core/graph";
import { generate } from "@/core/codegen";
import { cleanData, readHash, readProject, shareHash } from "@/core/project";
import { buildChain, parseRecipe, starterFor, toRecipe } from "@/core/recipe";
import { FAMOUS } from "@/core/famous";
import { SHOWCASE, TEMPLATES, starterProject } from "@/core/templates";
import type { DatasetId, Project } from "@/core/types";
import { ZOO } from "./zoo";

const types = (p: Project) => analyze(p).order.map((id) => p.nodes.find((n) => n.id === id)!.type);
const build = (text: string) => {
  const r = parseRecipe(text);
  return buildChain(r.layers, { name: "t", data: { id: "digits" }, goal: r.goal });
};

describe("editing", () => {
  it("adds a layer at the end when nothing is selected", () => {
    const p = insertAfter(build("dense 8"), null, makeNode("ReLU"));
    expect(types(p)).toEqual(["Input", "Flatten", "Linear", "ReLU", "Output"]);
    expect(analyze(p).ok).toBe(true);
  });

  it("splits a wire and heals it again on removal", () => {
    const p = build("conv 4 > relu");
    const node = makeNode("BatchNorm");
    const q = insertOnEdge(p, p.edges[1].id, node);
    expect(types(q)[2]).toBe("BatchNorm");
    const back = removeNodes(q, [node.id]);
    expect(types(back)).toEqual(types(p));
    expect(analyze(back).ok).toBe(true);
  });

  it("never removes Input or Output, and refuses loops", () => {
    const p = build("dense 8 > relu");
    expect(removeNodes(p, ["input", "output"]).nodes).toHaveLength(p.nodes.length);
    const [first, second] = [analyze(p).order[1], analyze(p).order[3]];
    expect(canConnect(p, second, first)).toBe(false);
    expect(connect(p, second, first)).toBe(p);
  });

  it("suggests branches for a new skip connection", () => {
    const p = build("conv 8 > relu > conv 8");
    const add = makeNode("Add");
    const conv = p.nodes.filter((n) => n.type === "Conv2d")[1];
    const q = insertAfter(p, conv.id, add);
    expect(analyze(q).ok).toBe(false);
    const options = branchCandidates(q, analyze(q), add.id);
    expect(options).toContain(p.nodes.find((n) => n.type === "ReLU")!.id);
    expect(options).not.toContain("input");
    const done = connect(q, options[options.length - 1], add.id);
    expect(sourcesOf(done, add.id)).toHaveLength(2);
    expect(analyze(done).ok).toBe(true);
  });

  it("leaves unconnected layers out of the code", () => {
    const p = build("dense 8");
    const q = { ...p, nodes: [...p.nodes, makeNode("LSTM")] };
    expect(analyze(q).ok).toBe(true);
    const g = generate(q, "pytorch");
    expect(g.ok && g.code).not.toContain("LSTM");
  });

  it("refuses to export a broken network", () => {
    const p = build("dense 8");
    const cut = { ...p, edges: p.edges.slice(1) };
    expect(generate(cut, "pytorch").ok).toBe(false);
  });

  it.each(Object.entries(ZOO))("%s is drawn without overlaps", (_n, p) => {
    const { nodes } = layout(p);
    for (const a of nodes)
      for (const b of nodes) {
        if (a.id >= b.id) continue;
        const [s, t] = [nodeSize(a.type), nodeSize(b.type)];
        const apart = a.x + s.w <= b.x || b.x + t.w <= a.x || a.y + s.h <= b.y || b.y + t.h <= a.y;
        expect(apart, `${a.id} and ${b.id}`).toBe(true);
      }
  });

  it("fills its rows evenly instead of leaving one layer alone on the last", () => {
    for (const [name, p] of Object.entries(ZOO)) {
      const rows = new Map<number, number>();
      for (const n of layout(p).nodes) rows.set(n.y + nodeSize(n.type).anchor, (rows.get(n.y + nodeSize(n.type).anchor) ?? 0) + 1);
      const last = rows.get(Math.max(...rows.keys()))!;
      if (rows.size > 1) expect(last, name).toBeGreaterThan(1);
    }
  });

  it("a shortcut runs straight between two branches and arches over a layer in its way", () => {
    const ends = (id: string, from: string, to: string) => {
      const { nodes } = TEMPLATES.find((t) => t.id === id)!.build();
      const find = (n: string) => nodes.find((x) => x.id === n)!;
      return straight(nodes, find(from), find(to));
    };
    expect(ends("gpt-neox", "embed", "add1")).toBe(true);
    expect(ends("yolo", "csp1", "join")).toBe(false);
  });
});

describe("recipes", () => {
  it("fills in what is missing", () => {
    expect(types(build("conv 32 > relu > pool > dense 10"))).toEqual(["Input", "Conv2d", "ReLU", "MaxPool2d", "Flatten", "Linear", "Output"]);
  });
  it("reports words it does not know", () => {
    expect(parseRecipe("conv 8 > banana > relu").unknown).toEqual(["banana"]);
  });
  it.each(TEMPLATES.map((t) => [t.id, t] as const))("%s survives a round trip through text", (_id, t) => {
    const p = t.build();
    const text = toRecipe(p);
    if (text === null) return;
    const again = buildChain(parseRecipe(text).layers, { name: "t", data: p.data, goal: parseRecipe(text).goal });
    expect(again.nodes.at(-1)!.params.goal).toBe(p.nodes.find((n) => n.type === "Output")!.params.goal);
    expect(again.nodes.filter((n) => n.type !== "Output").map((n) => [n.type, n.params])).toEqual(p.nodes.filter((n) => n.type !== "Output").map((n) => [n.type, n.params]));
  });
});

describe("famous networks", () => {
  const all = SHOWCASE.map((t) => [t.id, t, t.build()] as const);
  it.each(all)("%s is wired exactly as written, with nothing patched in", (id, _t, p) => {
    const written = FAMOUS.find((f) => f.id === id)!;
    const layers = "recipe" in written ? parseRecipe(written.recipe).layers.length : written.nodes.length;
    expect(p.nodes.length).toBe(layers + 2);
  });
  it("the U-Net rebuilds pictures", () => expect(all.find(([id]) => id === "unet")![2].nodes.at(-1)!.params.goal).toBe("rebuild"));
});

describe("finding objects and writing text", () => {
  const forData = (id: DatasetId, text: string) => {
    const layers = parseRecipe(text).layers;
    const nodes = [makeNode("Input", undefined, "input"), ...layers.map((l, i) => makeNode(l.type, l.params, `l${i}`)), makeNode("Output", undefined, "output")];
    return { ...starterProject(), data: { id }, nodes, edges: nodes.slice(1).map((n, i) => makeEdge(nodes[i].id, n.id)) };
  };

  it("a detector answers with 5 numbers plus the classes for every cell", () => {
    const a = analyze(forData("shapes", "conv 8 > pool 8"));
    expect(a.info.get("output")!.out!.shape).toEqual([8, 8, 8]);
    expect(analyze(forData("shapes", "conv 8 > flatten")).problem?.message).toMatch(/feature maps/);
  });

  it.each(["transformer 1 2 8", "attention 2", "bigru 8", "gru 8", "conv1d 8", "loop"])("a writing network cannot use %s as it is, and the fix works", (layer) => {
    const p = forData("text", `embed 8 > ${layer}`);
    const a = analyze(p);
    expect(a.problem?.id).toBe("l1");
    const fixed = autoFix(p);
    expect(analyze(fixed).problem).toBeNull();
    expect(fixed.nodes.map((n) => n.type)).not.toEqual(expect.arrayContaining(["TransformerEncoder"]));
  });

  it("a game gets one score per move and cannot be rebuilt", () => {
    const p = forData("catch", "flatten");
    expect(analyze(p).info.get("output")!.out!.shape).toEqual([3]);
    p.nodes.at(-1)!.params.goal = "rebuild";
    expect(analyze(p).problem?.message).toMatch(/every move/);
    expect(analyze(autoFix(p)).problem).toBeNull();
  });

  it("keeps a single class for a detector but not for a classifier", () => {
    expect(cleanData({ id: "boxes", classNames: ["cat"] }).classNames).toEqual(["cat"]);
    expect(cleanData({ id: "images", classNames: ["cat"] }).classNames).toHaveLength(2);
  });
});

describe("changing the data", () => {
  it.each(DATASET_IDS)("has a working network for %s", (id) => {
    const p = starterFor({ ...starterProject(), data: { id } });
    expect(parseRecipe(toRecipe(p)!).unknown).toEqual([]);
    expect(analyze(p).problem).toBeNull();
    expect(generate(p, "pytorch").ok && generate(p, "keras").ok).toBe(true);
  });
});

describe("opening projects", () => {
  it.each(Object.entries(ZOO))("%s survives a share link", (_n, p) => {
    const q = readHash(shareHash(p))!;
    expect(types(q)).toEqual(types(p));
    expect(analyze(q).totalParams).toBe(analyze(p).totalParams);
  });

  it("does not let a link put its own code into the export", () => {
    const evil = '10)\n        __import__("os").system("x")#';
    const raw = JSON.parse(JSON.stringify(starterProject()));
    raw.name = `a"""\n${evil}`;
    raw.training = { optimizer: evil, lr: evil, batchSize: evil, epochs: evil };
    raw.data = { id: "csv", columns: [`a"]\n${evil}`], labelColumn: evil, classNames: ["x", evil] };
    raw.nodes = raw.nodes.map((n: object) => ({ ...n, params: { filters: evil, units: evil, goal: evil, output: evil } }));
    const p = readProject({ ...raw, nodes: raw.nodes.filter((n: { type: string }) => !/Conv|Pool/.test(n.type)), edges: [] });
    const chain = buildChain([{ type: "Linear", params: p.nodes.find((n) => n.type === "Linear")!.params }], { name: p.name, data: p.data });
    for (const f of ["pytorch", "keras"] as const) {
      const g = generate(chain, f);
      if (!g.ok) throw new Error(g.error);
      // The text may appear inside a quoted string, never as a line of its own.
      for (const line of g.code.split("\n")) expect(line).not.toMatch(/^\s*(10\)|__import__)/);
      expect(g.code.match(/"""/g)!.length % 2).toBe(0);
    }
  });

  it.each([
    ["nonsense", { hello: 1 }],
    ["an unknown layer", { version: 2, nodes: [{ id: "a", type: "Nope" }], edges: [] }],
    ["an inherited name", { version: 2, nodes: [{ id: "a", type: "constructor" }], edges: [] }],
    ["a loop", { version: 2, nodes: [{ id: "a", type: "ReLU" }, { id: "b", type: "ReLU" }], edges: [{ source: "a", target: "b" }, { source: "b", target: "a" }] }],
  ])("turns away %s with a message", (_n, raw) => {
    expect(() => readProject(raw)).toThrow(/project/);
  });

  it("opens files saved by the first version", () => {
    const node = (id: string, layerType: string, params = {}) => ({ id, type: "layer", position: { x: 0, y: 0 }, data: { layerType, label: id, params } });
    const p = readProject({
      version: 1,
      mode: "beginner",
      nodes: [node("i", "Input", { inChannels: 1, height: 28, width: 28 }), node("c", "Conv2d", { outChannels: 9, kernelSize: 5, stride: 1, padding: 2 }), node("b", "BatchNorm2d"), node("f", "Flatten"), node("o", "Output", { numClasses: 10 })],
      edges: [["i", "c"], ["c", "b"], ["b", "f"], ["f", "o"]].map(([source, target]) => ({ id: source, source, target })),
    });
    expect(types(p)).toEqual(["Input", "Conv2d", "BatchNorm", "Flatten", "Output"]);
    expect(p.nodes[1].params).toMatchObject({ filters: 9, kernel: 5, padding: 2 });
    expect(analyze(p).ok).toBe(true);
  });
});

describe("spreadsheets", () => {
  const rows = Array.from({ length: 12 }, (_, i) => `${i},"a, ""b""",${i % 2 ? "yes" : "no"}`).join("\n");
  it("reads quotes, finds numeric columns and classes", () => {
    const t = parseCsv(`size,note,answer\r\n${rows}\n`);
    expect(t.rows[0]).toEqual(["0", 'a, "b"', "no"]);
    expect(describeTable(t)).toEqual({ id: "csv", columns: ["size"], labelColumn: "answer", classNames: ["no", "yes"] });
    expect(() => describeTable(t, "note")).toThrow(/different values/);
  });
});

describe("networks with two inputs", () => {
  const seen = () => build("conv 4 s2 > relu > globalavg > dense 16 > match");
  it("offers to add the captions a Match layer needs", () => {
    const p = insertAfter(build("conv 4 s2 > relu > globalavg > dense 16"), null, makeNode("Match"));
    expect(analyze(p).problem?.message).toContain("captions");
    const fixed = autoFix(p);
    expect(analyze(fixed).problem).toBeNull();
    expect(types(fixed)).toContain("Captions");
    expect(analyze(fixed).info.get("output")!.out!.shape).toEqual([10]);
    expect(analyze(fixed).info.get("output")!.params).toBe(0);
  });
  it("survives sharing", () => {
    const p = autoFix(seen());
    const back = readHash(shareHash(p))!;
    expect(analyze(back).ok).toBe(true);
    expect(analyze(back).totalParams).toBe(analyze(p).totalParams);
  });
  it("adds captions beside the network, not into it, and nothing can feed them", () => {
    const p = build("conv 4 > relu");
    const node = makeNode("Captions");
    const q = insertOnEdge(p, p.edges[0].id, node);
    expect(q.edges).toEqual(p.edges);
    expect(analyze(q).ok).toBe(true);
    expect(canConnect(q, "input", node.id)).toBe(false);
  });
  it("does not let captions pass for data", () => {
    const p = autoFix(seen());
    const [captions] = p.nodes.filter((n) => n.type === "LastStep");
    const wrong = connect(p, captions.id, "output");
    expect(analyze(wrong).problem?.message).toContain("Match");
  });
  it("connects the letters to an Engram", () => {
    const r = parseRecipe("embed 16");
    const p = insertAfter(buildChain(r.layers, { name: "t", data: { id: "text" } }), null, makeNode("Engram"));
    expect(analyze(p).ok).toBe(false);
    const fixed = autoFix(p);
    expect(analyze(fixed).problem).toBeNull();
    expect(sourcesOf(fixed, fixed.nodes.find((n) => n.type === "Engram")!.id)).toContain("input");
  });
});
