"use client";

import { useRouter } from "next/navigation";
import { useMemo, useState, type ReactNode } from "react";
import { FIRST_RECIPE } from "./recipes";

type Tools = typeof import("./RecipePreview");

/** Type layers and watch the network change. The code that reads them is only loaded once someone is about to type. */
export function Playground({ children }: { children: ReactNode }) {
  const router = useRouter();
  const [text, setText] = useState(FIRST_RECIPE);
  const [tools, setTools] = useState<Tools | null>(null);
  const read = useMemo(() => tools?.readRecipe(text), [tools, text]);

  const load = async () => {
    const loaded = await import("./RecipePreview");
    setTools(loaded);
    return loaded;
  };
  const go = async () => router.push((tools ?? (await load())).recipeLink(text));

  return (
    <section className="playground" onPointerEnter={() => void load()}>
      <label htmlFor="recipe">Try it: type some layers</label>
      <div className="recipe-row">
        <input id="recipe" className="field mono" value={text} spellCheck={false} onFocus={() => void load()} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && void go()} />
        <button type="button" className="btn primary" onClick={() => void go()}>
          Open in the builder
        </button>
      </div>
      {tools && read ? <tools.RecipePreview read={read} /> : children}
    </section>
  );
}
