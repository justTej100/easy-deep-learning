import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { generate, toNotebook } from "@/core/codegen";
import { resolveData } from "@/core/datasets";
import { analyze } from "@/core/graph";
import { LAYER_TYPES } from "@/core/layers";
import { ZOO } from "./zoo";

/** With EXPORT_DIR set, every export is written out for scripts/check_exports.py to run. */
const dir = process.env.EXPORT_DIR;

describe("exports", () => {
  it("the test networks cover every layer", () => {
    const seen = new Set(Object.values(ZOO).flatMap((p) => p.nodes.map((n) => n.type)));
    expect(LAYER_TYPES.filter((t) => !seen.has(t))).toEqual([]);
  });

  it.each(Object.entries(ZOO))("%s generates complete code", (name, project) => {
    const a = analyze(project);
    expect(a.problem).toBeNull();
    const d = resolveData(project.data);
    if (dir) mkdirSync(dir, { recursive: true });
    for (const framework of ["pytorch", "keras"] as const) {
      const g = generate(project, framework);
      if (!g.ok) throw new Error(g.error);
      expect(g.code).not.toMatch(/undefined|NaN|\[object/);
      if (dir) {
        writeFileSync(join(dir, `${name}.${framework}.py`), g.code);
        writeFileSync(join(dir, `${name}.${framework}.ipynb`), JSON.stringify(toNotebook(project, g.sections)));
      }
    }
    if (dir) {
      const out = a.info.get("output")!.out!.shape;
      const meta = { params: a.totalParams, input: d.input.shape, tokens: Boolean(d.input.tokens), vocab: d.vocab, out, data: d.id };
      writeFileSync(join(dir, `${name}.json`), JSON.stringify(meta));
    }
  });
});
