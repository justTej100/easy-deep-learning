import type { ReactNode } from "react";
import { Playground } from "./Playground";
import { RecipePreview, readRecipe } from "./RecipePreview";
import { FIRST_RECIPE } from "./recipes";
import { SiteHeader } from "./SiteHeader";

export function LandingPage({ children }: { children: ReactNode }) {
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

        <Playground>
          <RecipePreview read={readRecipe(FIRST_RECIPE)} />
        </Playground>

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
