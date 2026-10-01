"use client";

import { useRouter } from "next/navigation";
import { useMemo, useState, type ReactNode } from "react";
import { analyze } from "@/core/graph";
import { shareHash } from "@/core/project";
import { RECIPE_WORDS, buildChain, parseRecipe } from "@/core/recipe";
import { NetworkSketch } from "./NetworkSketch";
import { SiteHeader } from "./SiteHeader";

export function LandingPage({ children }: { children: ReactNode }) {
  const router = useRouter();
  const [text, setText] = useState("conv 16 > relu > pool > conv 32 > relu > pool > dense 64 > relu");
  const recipe = useMemo(() => parseRecipe(text), [text]);
  const project = useMemo(() => buildChain(recipe.layers, { name: "My network", data: { id: "digits" }, goal: recipe.goal }), [recipe]);
  const weights = useMemo(() => analyze(project).totalParams, [project]);
  const go = () => router.push(`/builder${shareHash(project)}`);

  return (
    <div className="landing">
      <SiteHeader>
        <a href="#architectures" className="btn wide-only">
          Famous networks
        </a>
      </SiteHeader>

      <main>
        <section className="hero">
          <h1>Draw a neural network. Get code that runs.</h1>
          <p>Add layers, see the shape of your data at every step, then train the result in Google Colab. No account, and no code to write.</p>
        </section>

        <section className="playground">
          <label htmlFor="recipe">Try it: type some layers</label>
          <div className="recipe-row">
            <input id="recipe" className="field mono" value={text} spellCheck={false} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && go()} />
            <button type="button" className="btn primary" onClick={go}>
              Open in the builder
            </button>
          </div>
          <div className="recipe-preview">
            <NetworkSketch project={project} label="The network you typed" />
          </div>
          <div className="playground-foot hint">
            <span>{recipe.unknown.length ? `Skipping ${recipe.unknown.map((w) => `“${w}”`).join(", ")}.` : `${weights.toLocaleString("en-US")} weights. Reads handwritten digits.`}</span>
            <span>Try {RECIPE_WORDS.slice(0, 8).join(", ")}</span>
          </div>
        </section>

        {children}

        <section className="points">
          <div>
            <h2>Every layer is drawn as its output</h2>
            <p>Sheets for images, neurons for lists, steps for sequences. You can see an image shrink and its channels grow.</p>
          </div>
          <div>
            <h2>Mistakes come with a fix</h2>
            <p>When two layers do not fit, you get a plain explanation and usually a button that repairs it.</p>
          </div>
          <div>
            <h2>Real PyTorch or Keras</h2>
            <p>Export a full training script or a Colab notebook, with the data loading and training loop included.</p>
          </div>
        </section>
      </main>

      <footer className="landing-foot">Your work stays in your browser unless you share it.</footer>
    </div>
  );
}
