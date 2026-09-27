# easy deep learning

Draw a neural network in the browser, see the shape of the data at every step, and train it in Google Colab. There are no accounts and no backend.

## What it does

- **Draws your network.** Every layer is a picture of its output: sheets for images, neurons for lists, steps for sequences.
- **Does more than sorting.** Networks can pick a label, find objects with boxes (YOLO-style), or write text one letter at a time (GPT-style).
- **Builds in a few clicks.** Click a layer to add it, press **+** on a wire to insert one, or type `conv 32 > relu > pool > dense 64`.
- **Explains mistakes.** When two layers do not fit, you get a plain explanation and usually a button that fixes it.
- **Follows the data.** Step through the network one layer at a time.
- **Writes the code.** A full PyTorch or Keras script with data loading and a training loop. Click a layer to find its lines.
- **Trains in Colab.** *Open in Colab* downloads a notebook and opens Colab, where you upload it and choose Run all. Nothing trains on this site.
- **Starts from something that works.** Fourteen templates, including a YOLO-style detector, a tiny GPT, a vision transformer, a MobileNet-style net, skip connections and an autoencoder.
- **Keeps your work.** It saves in your browser, and you can share a link or save a file.

Data can be a built-in set (MNIST, Fashion-MNIST, CIFAR-10, Shakespeare and small generated ones), your own spreadsheet, folders of images, photos labeled in the YOLO format, or any text file.

The detector is a small one-scale network trained from scratch, not a pretrained YOLO release.

## Run it

```bash
npm install
npm run dev
```

Open [http://localhost:3456](http://localhost:3456). Use Node 22.12 or newer.

| Command | What it does |
| --- | --- |
| `npm test` | Tests the editing rules, shapes, project files and generated code |
| `npm run lint` | Lints |
| `npm run build` | Production build |

### Check the generated code for real

The unit tests do not run Python. This does, in an environment with `torch`, `torchvision`, `keras`, `pandas` and `matplotlib`:

```bash
EXPORT_DIR=/tmp/exports npx vitest run tests/exports.test.ts
python scripts/check_exports.py /tmp/exports pytorch
python scripts/check_exports.py /tmp/exports keras
```

Add `1/3`, `2/3` and `3/3` to split the work across processes.

## Where things are

- `src/core`: everything about networks, with no interface code
  - `layers.ts`: one entry per layer, with its settings, shape rule, weight count, explanation and code
  - `graph.ts`: checking, editing and arranging a network
  - `codegen.ts`: PyTorch, Keras and notebooks
  - `tasks.ts`: the Python for finding objects and writing text
  - `recipe.ts`: the `conv 32 > relu` text format
  - `datasets.ts`, `templates.ts`, `project.ts`: data, examples, and saving and sharing
- `src/components/Glyph.tsx`: the layer drawings
- `src/components/builder`: the builder
- `src/app`: pages and styles

To add a layer, add its name in `types.ts`, its entry in `layers.ts` and its drawing in `Glyph.tsx`, then add a network that uses it to `tests/zoo.ts`.
