# easy deep learning

Draw a neural network in the browser, see the shape of the data at every step, and train it in Google Colab. There are no accounts and no backend.

## What it does

- **Draws your network.** Every layer is a picture of its output: sheets for images, neurons for lists, steps for sequences.
- **Does more than sorting.** Networks can pick a label, find objects with boxes (YOLO-style), or write text one letter at a time (GPT-style).
- **Builds in a few clicks.** Click a layer to add it, press **+** on a wire to insert one, or type `conv 32 > relu > pool > dense 64`.
- **Matches pictures with words.** Add captions as a second stream and a Match layer, as in CLIP. After training you can swap in other class names.
- **Explains mistakes.** When two layers do not fit, you get a plain explanation and usually a button that fixes it.
- **Follows the data.** Step through the network one layer at a time.
- **Writes the code.** A full PyTorch or Keras script with data loading and a training loop. Click a layer to find its lines.
- **Trains in Colab.** *Open in Colab* downloads a notebook and opens Colab, where you upload it and choose Run all. Nothing trains on this site.
- **Opens famous networks.** 142 of them, one click from the landing page and sized for a free Colab GPU:
  - *See:* Perceptron, LeNet, AlexNet (small, and at its original size), Network in Network, VGG, GoogLeNet, U-Net, Highway, ResNet-18 and 50, Wide ResNet, ResNeXt, DenseNet, SqueezeNet, Xception, SENet, MobileNetV2 and V3, ShuffleNetV2, EfficientNet, ViT, Swin, MLP-Mixer, gMLP, PoolFormer, ConvMixer, ConvNeXt V2, KAN, YOLO, YOLO11, DnCNN, ESPCN, CBAM, GhostNet, RegNet, RepVGG, EfficientNetV2, MaxViT, FocalNet, NAFNet, StarNet, Vision Mamba, CLIP, MambaVision, YOLOv12, JiT, ViT-5, Non-local Network, Res2Net, SKNet, ECA-Net, Coordinate Attention, RepLKNet, Visual Attention Network, InceptionNeXt, MobileNetV4, Denoising Autoencoder, VQ-VAE, Attention U-Net, RCAN, Perceiver, CaiT, SegFormer, MobileViT, Restormer, Maxout, CapsNet, SIREN
  - *Read and write:* WaveNet, BERT, GPT-2, Linear Transformer, DeltaNet, Gated DeltaNet, FNet, GPT-NeoX, Mamba, RetNet, Mixtral, Llama 3, DeepSeek-V3, BitNet, Griffin, xLSTM, Differential Transformer, Qwen3-Next, Gemma 3, Kimi Linear, Kimi K3, LSTM, TextCNN, the original Transformer, TCN, S4, Hyena, Mistral 7B, Mamba-2, Jamba, OLMo 2, RWKV-7, Qwen3, gpt-oss, LFM2, DeltaProduct, Tiny Recursive Model, Ouro, Canon Layers, Hyper-Connections (mHC), Engram, Exclusive Self Attention, Mamba-3, Nemotron 3 Super, DeepSeek-V4, GLM-130B, DeepSeekMoE, DeepSeek-V2, Native Sparse Attention, Kimi K2, GLM-4.5, DeepSeek-V3.2, MiMo-V2-Flash, GLM-5, Sparse Transformer, ALBERT, Longformer, Linformer, Performer, Attention Free Transformer, Primer, BLOOM, nGPT, MiniMax-01, SmolLM3, Falcon-H1, Hierarchical Attention Network, QRNN, Product-Key Memory, H3, LRU, RWKV-4, minGRU
- **Explains them.** Every famous network has its own page: the problem it solved, how it works step by step, what is inside its blocks, the shape of the data after every layer, and things to try.
- **Starts from something simple.** Eight small networks to learn from.
- **Keeps your work.** It saves in your browser, and you can share a link or save a file.

Data can be a built-in set (MNIST, Fashion-MNIST, CIFAR-10, Shakespeare and small generated ones), your own spreadsheet, folders of images, photos labeled in the YOLO format, or any text file.

The famous networks use the blocks from the papers, but they are small and start untrained. Each card says what was left out. The detector, for example, has one output scale instead of three.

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
| `node scripts/check_bundle.mjs` | After a build: fails if visitors would have to download much more |

### Check the generated code for real

The unit tests do not run Python. This does, in an environment with `torch`, `torchvision`, `keras`, `pandas` and `matplotlib`:

```bash
EXPORT_DIR=/tmp/exports npx vitest run tests/exports.test.ts
python scripts/check_exports.py /tmp/exports pytorch
python scripts/check_exports.py /tmp/exports keras
```

Add `1/3`, `2/3` and `3/3` to split the work across processes.

### Keep it fast and learning

Every push runs these on GitHub, next to the checks above:

| Check | Fails when |
| --- | --- |
| `tests/speed.test.ts` | the builder gets several times slower at checking, arranging or exporting |
| `scripts/check_bundle.mjs` | the pages get much heavier |
| `tests/published.test.ts` | a block no longer has the weight count published for the original network |
| `scripts/check_learning.py` | a template learns much worse, or takes over three times as long per training step |

`check_learning.py` trains every template for a few seconds on made-up data and compares it with `scripts/learning_budgets.json`. After a change that is meant to move those numbers, run it with `--update`:

```bash
python scripts/check_learning.py /tmp/exports --update
```

## Where things are

- `src/core`: everything about networks, with no interface code
  - `layers.ts`: one entry per layer, with its settings, shape rule, weight count, explanation and code
  - `vision.ts`, `mixing.ts`, `llm.ts`, `recent.ts`, `backbones.ts`, `pictures.ts`, `attention.ts`, `memory.ts`, `frontier.ts`: the same for the blocks of well-known networks, with their Python in the matching `…Code.ts` files
  - `famous.ts`: the famous networks, with sources and what was simplified
  - `explain.ts`: the text of their pages
  - `inside.ts`: what happens inside each block, step by step
  - `graph.ts`: checking, editing and arranging a network
  - `codegen.ts`: PyTorch, Keras and notebooks
  - `tasks.ts`: the Python for finding objects and writing text
  - `recipe.ts`: the `conv 32 > relu` text format
  - `datasets.ts`, `templates.ts`, `project.ts`: data, examples, and saving and sharing
- `src/components/Glyph.tsx`: the layer drawings
- `src/components/builder`: the builder
- `src/app`: pages and styles. `networks/[id]` is the page of one famous network

To add a layer, add its name in `types.ts`, its entry in `layers.ts` or one of the files for well-known networks and its drawing in `Glyph.tsx`, describe a block's steps in `inside.ts`, then add a network that uses it to `tests/zoo.ts`.
