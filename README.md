# easy deep learning

Draw a neural network in the browser, see the shape of the data at every step, and train it in Google Colab. There are no accounts and no backend.

## What it does

- **Draws your network.** Every layer is a picture of its output: sheets for images, neurons for lists, steps for sequences.
- **Does more than sorting.** Networks can pick a label, find objects with boxes (YOLO-style), or write text one letter at a time (GPT-style).
- **Learns by playing.** One dataset is a small game. The network starts with random moves and learns from rewards alone (deep Q-learning).
- **Builds in a few clicks.** Click a layer to add it, press **+** on a wire to insert one, or type `conv 32 > relu > pool > dense 64`.
- **Matches pictures with words.** Add captions as a second stream and a Match layer, as in CLIP. After training you can swap in other class names.
- **Explains mistakes.** When two layers do not fit, you get a plain explanation and usually a button that fixes it.
- **Follows the data.** Step through the network one layer at a time.
- **Writes the code.** A full PyTorch or Keras script with data loading and a training loop. Click a layer to find its lines.
- **Trains in Colab.** *Open in Colab* downloads a notebook and opens Colab, where you upload it and choose Run all. Nothing trains on this site.
- **Opens famous networks.** 268 of them, with a search on the landing page, sized for a free Colab GPU:
  - *See:* Perceptron, LeNet-5, AlexNet, AlexNet, original size, Network in Network, Maxout Network, VGG-16, GoogLeNet, ResNet-18, ResNet-50, Highway Network, DenseNet, SqueezeNet, ResNeXt, Wide ResNet, Xception, SENet, Non-local Network, CapsNet, MobileNetV1, MobileNetV2, ShuffleNetV2, CBAM, MobileNetV3, EfficientNet, Res2Net, SKNet, ECA-Net, HRNet, Vision Transformer, GhostNet, RegNet, ResNeSt, Swin Transformer, MLP-Mixer, gMLP, PoolFormer, RepVGG, EfficientNetV2, Coordinate Attention, Perceiver, CaiT, SegFormer, MobileViT, NFNet, Pyramid Vision Transformer, CvT, CSWin Transformer, BoTNet, Compact Convolutional Transformer, RedNet, ResMLP, S²-MLP, GFNet, ConvMixer, MaxViT, FocalNet, RepLKNet, Visual Attention Network, MobileOne, DaViT, UniFormer, EfficientViT, ODConv, InternImage, HorNet, Vision GNN, ConvNeXt V2, InceptionNeXt, UniRepLKNet, FasterNet, RepViT, DINOv2, EVA-02, KAN, StarNet, Vision Mamba, MambaVision, MobileNetV4, SAM 2 Encoder, DINOv3, Continuous Thought Machine, ViT-5
  - *Find objects:* YOLOX, YOLOv7, RTMDet, YOLO, RT-DETR, YOLO11, YOLOv9, YOLOv10, YOLOv12, YOLOv13, YOLO26
  - *Make and repair pictures:* Denoising Autoencoder, Variational Autoencoder, U-Net, DnCNN, ESPCN, VQ-VAE, Attention U-Net, RCAN, U-Net++, DeepLabV3+, U²-Net, DDPM U-Net, Restormer, Masked Autoencoder, NAFNet, SegNeXt, U-ViT, Finite Scalar Quantization, TiTok, FLUX.1, SANA, DC-AE, JiT
  - *Pictures and words:* CLIP, CoCa, SigLIP, BLIP-2 Q-Former
  - *Read and write:* LSTM, TextCNN, Memory Network, WaveNet, Hierarchical Attention Network, QRNN, Transformer, BERT, TCN, GPT-2, Sparse Transformer, ALBERT, Product-Key Memory, Transformer-XL, Linear Transformer, Longformer, Linformer, Performer, DeBERTa, Funnel-Transformer, DeltaNet, FNet, Attention Free Transformer, Primer, SRU++, Nyströmformer, Switch Transformer, GPT-NeoX, S4, GLM-130B, BLOOM, H3, PaLM, S5, Mega, Mamba, RetNet, Mixtral 8x7B, Hyena, Mistral 7B, LRU, RWKV-4, MegaByte, Llama 3, Gated DeltaNet, DeepSeek-V3, BitNet b1.58, Griffin, xLSTM, Differential Transformer, Mamba-2, Jamba, OLMo 2, DeepSeekMoE, DeepSeek-V2, nGPT, minGRU, ModernBERT, Mixture-of-Depths, Gemma 2, OLMoE, Infini-attention, TTT-Linear, HGRN2, RWKV-6, Byte Latent Transformer, Qwen3-Next, Kimi Linear, Gemma 3, RWKV-7, Qwen3, gpt-oss, LFM2, DeltaProduct, Tiny Recursive Model, Ouro, Canon Layers, Hyper-Connections (mHC), Native Sparse Attention, Kimi K2, GLM-4.5, DeepSeek-V3.2, MiniMax-01, SmolLM3, Falcon-H1, xLSTM 7B, Llama 4, Gemma 3n, Step-3, Granite 4.0, MoBA, T6, Forgetting Transformer, Brumby, H-Net, DyT, Mixture-of-Recursions, Kimi K3, Engram, Exclusive Self Attention, Mamba-3, Nemotron 3 Super, DeepSeek-V4, MiMo-V2-Flash, GLM-5, Trinity Large
  - *Sounds and signals:* N-BEATS, Conformer, ECAPA-TDNN, CfC, Whisper encoder, E-Branchformer, DLinear, PatchTST, TSMixer, iTransformer, TimesFM, LinOSS, Tiny Time Mixers, Chronos-2
  - *Act and plan:* Dueling Network, AlphaGo Zero, GTrXL, Decision Transformer, RMA, RT-1, BBF, TD-MPC2, Diffusion Policy, ACT, IMPALA with Soft MoE, SimBa, Genie, DINO-WM, OpenVLA, π0, SimBaV2, V-JEPA 2, GR00T N1
  - *Tables and points:* Set Transformer, SIREN, DCN-V2, Fourier Neural Operator, FT-Transformer, RealMLP, TabM, Transolver
- **Explains them.** Every famous network has its own page: the problem it solved, how it works step by step, what is inside its blocks, the shape of the data after every layer, and things to try.
- **Starts from something simple.** Nine small networks to learn from.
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
  - Every file with a matching `…Code.ts`, such as `vision.ts`, `llm.ts`, `robots.ts` or `speech.ts`: the same for one family of well-known networks. Their Python is in the `…Code.ts` file
  - `famous.ts`: the famous networks, with sources and what was simplified
  - `explain.ts`: the text of their pages
  - `inside.ts`: what happens inside each block, step by step
  - `graph.ts`: checking, editing and arranging a network
  - `codegen.ts`: PyTorch, Keras and notebooks
  - `tasks.ts`: the Python for finding objects and writing text
  - `play.ts`: the game, and the Python that learns to play it
  - `groups.ts`: the famous networks sorted by what they do
  - `recipe.ts`: the `conv 32 > relu` text format
  - `datasets.ts`, `templates.ts`, `project.ts`: data, examples, and saving and sharing
- `src/components/Glyph.tsx`: the layer drawings
- `src/components/builder`: the builder
- `src/app`: pages and styles. `networks/[id]` is the page of one famous network

To add a layer, add its name in `types.ts`, its entry in `layers.ts` or one of the files for well-known networks and its drawing in `Glyph.tsx`, describe a block's steps in `inside.ts`, then add a network that uses it to `tests/zoo.ts`.
