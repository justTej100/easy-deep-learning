import { analyze } from "@/core/graph";
import { shareHash } from "@/core/project";
import { RECIPE_WORDS, buildChain, parseRecipe } from "@/core/recipe";
import type { Project } from "@/core/types";
import { NetworkSketch } from "./NetworkSketch";

export type Read = { project: Project; unknown: string[] };

/** Turn typed layers into a network. */
export function readRecipe(text: string): Read {
  const recipe = parseRecipe(text);
  return { project: buildChain(recipe.layers, { name: "My network", data: { id: "digits" }, goal: recipe.goal }), unknown: recipe.unknown };
}

/** The link that opens typed layers in the builder. */
export const recipeLink = (text: string) => `/builder${shareHash(readRecipe(text).project)}`;

export function RecipePreview({ read: { project, unknown } }: { read: Read }) {
  return (
    <>
      <div className="recipe-preview">
        <NetworkSketch project={project} label="The network you typed" />
      </div>
      <div className="playground-foot hint">
        <span>{unknown.length ? `Skipping ${unknown.map((w) => `“${w}”`).join(", ")}.` : `${analyze(project).totalParams.toLocaleString("en-US")} weights. Reads handwritten digits.`}</span>
        <span>Try {RECIPE_WORDS.slice(0, 8).join(", ")}</span>
      </div>
    </>
  );
}
