import { autoFix } from "@/core/graph";
import { buildChain, parseRecipe } from "@/core/recipe";
import { TEMPLATES, wired } from "@/core/templates";
import type { DatasetId, Project } from "@/core/types";
import { cleanData } from "@/core/project";

const chain = (data: DatasetId, text: string, extra: object = {}): Project => {
  const r = parseRecipe(text);
  if (r.unknown.length) throw new Error(`Unknown words: ${r.unknown}`);
  return buildChain(r.layers, { name: text.slice(0, 50), data: cleanData({ id: data, ...extra }), goal: r.goal });
};

const csv = { columns: ["age", 'he said "hi"', "c"], labelColumn: "kind", classNames: ["a", "b"] };

/** Networks that together use every layer, with awkward settings. */
export const ZOO: Record<string, Project> = {
  ...Object.fromEntries(TEMPLATES.map((t) => [`template_${t.id.replace(/-/g, "_")}`, t.build()])),
  image_odd_padding: chain("digits", "conv 6 5x5 s2 pad1 > leakyrelu 0.2 > avgpool 2 > layernorm > gelu > dropout 0.1"),
  image_loop: chain("cifar10", "conv 8 > loop 3 > sigmoid > pool > globalavg > softmax > dense 7 > batchnorm > loop 2"),
  image_reshape: chain("digits", "flatten > dense 32 > reshape 2 4 4 > conv 4"),
  series_conv: chain("waves", "conv1d 6 4x4 s2 pad1 > batchnorm > layernorm > lstm 5 2 > dense 4"),
  series_bidirectional: chain("waves", "dense 6 > bigru 5 2 > relu"),
  series_autoencoder: chain("waves", "flatten > dense 8 > rebuild"),
  text_gpt: chain("reviews", "embed 7 > position > dense 12 > gpt 2 3 16 > attention 4 > loop 2 > bilstm 4 1"),
  points_autoencoder: chain("circles", "dense 3 > rebuild"),
  csv_mlp: chain("csv", "dense 8 > relu", csv),
  detect_chain: chain("shapes", "convblock 6 5 2 > csp 5 2 > sppf > silu > depthwise 8 5 2 > upsample 2 > pool"),
  detect_folder: chain("boxes", "convblock 4 3 2 > pool 4", { channels: 1, size: 32, classNames: ["cat"] }),
  detect_autoencoder: chain("shapes", "pool 8 > flatten > dense 8 > rebuild"),
  text_gru: chain("text", "embed 6 > gru 8 2 > batchnorm", { size: 16 }),
  text_swapped: chain("text", "embed 8 > position > transformer 1 2 8 > bilstm 4 > attention 2", { size: 12 }),
  text_gpt2_parts: chain("text", "embed 12 > learnedpos > causalattention 3 > ffn 20 > swiglu 14 > situglu 10 > rmsnorm > situ", { size: 20 }),
  text_memories: chain("text", "embed 12 > linearattention 2 > deltanet 3 > gateddelta 2 > kda 4 > rmsnorm", { size: 37 }),
  text_kimi_parts: chain("text", "embed 12 > kda 2 > moe 5 2 6 > mla 3 5 > latentmoe 3 3 6 7 > gatedmla 2 4", { size: 20 }),
  series_memory: chain("waves", "dense 8 > gateddelta 2 > ffn 9 > globalavg > rmsnorm"),
  image_blocks: chain("cifar10", "conv 7 3x3 > residual 10 s2 > seresidual 10 > bottleneck 9 > convnext 5 > convnextv1 3 > se 4 > inverted 9 3 5 > mbconv 11 1 3 2 > noise 0.2 > lrn"),
  image_more_blocks: chain("cifar10", "conv 8 > resnext 16 1 4 > widebottleneck 24 2 > fire 4 6 7 > xception 12 3 2 > xception 12 1 > shuffle 16 2 > shuffle 16 > convmixer 5 > poolformer 2"),
  image_attention: chain("cifar10", "conv 10 > preact 10 > preact 12 2 > c2psa 2 > pool 2 > patches 4 6 > gmlp 10 > fourier > flatten > highway > kan 5 3"),
  image_wide_attention: chain("cifar10", "conv 256 4x4 s4 pad0 > c2psa 1 > globalavg"),
  image_blocks_odd: chain("digits", "conv 9 g1 > conv 12 g3 s2 pad0 > denseblock 3 5 > inception 3 4 5 2 3 2 > merge 8 > swin 2 3 > shiftedswin 4 3 > upconv 5 3 > pool 4"),
  image_windows: chain("images", "conv 8 2x2 s2 pad0 > swin 2 4 > shiftedswin 2 4 > swin 1 3 > globalavg", { channels: 3, size: 48, classNames: ["a", "b"] }),
  image_denoiser: chain("cifar10", "noise 0.3 > conv 6 > pool > upconv 4 > rebuild"),
  series_mixer: chain("waves", "dense 8 > mixer 6 10 > mamba 1 3"),
  text_modern: chain("text", "embed 12 > rotary 6 3 > gatedrotary 3 1 > mamba 2 4 > moe 4 1 6", { size: 21 }),
  text_past_only: chain("text", "embed 12 > wavenet 1 > wavenet 4 3 > causalgmlp 10 > retention 3 > diffattention 2 1 > griffin 3 > xlstm 3 > kan 6 2 > highway", { size: 21 }),
  text_options: chain("text", "embed 12 > localrotary 3 1 4 > gemmaattention 2 1 5 > gemmaffn 14 > geglu 9 > bitrotary 2 2 > bitswiglu 10 > mixtral 3 2 7", { size: 21 }),
  image_third_blocks: chain("cifar10", "conv 8 > regnet 12 2 3 > regnet 12 1 4 > cbamresidual 9 > cbam 4 > ghost 7 9 > seghost 10 21 5 2 > seghost 10 14 3 > repvgg 10 > repvgg 12 2 > fusedmbconv 12 1 > fusedmbconv 14 3 5 > globalmax"),
  image_third_attention: chain("cifar10", "conv 12 > focal 1 > focal 3 > naf > star 2 > gridswin 3 4 > pixelshuffle 2 > pool 4 > patches 4 6 > bimamba 1 3 > bimamba 2 2"),
  captions_added: autoFix(chain("fashion", "conv 6 s2 > relu > globalavg > dense 12 > match")),
  text_recent: chain("text", "embed 12 > canon > canon 2 > exclusive 3 1 > deltaproduct 2 3 > gateddeltaproduct 3 2 > mamba3 3 8 > csa 2 3 4 > hca 3 5 2 > mhc 1 2 9 > ihc 2 3 7 > looped 3 2 2 11", { size: 21 }),
  text_engram: wired("engram", "Engram", "", { id: "text", size: 14 }, [["embed", "Embedding", { dim: 10 }], ["one", "Engram", { grams: 4, tables: 3, rows: 50, size: 3 }], ["two", "Engram", { grams: 2, tables: 1, rows: 16, size: 5 }]], ["input>one>two>output", "input>embed>one", "input>two"]).build(),
  text_recursive: chain("reviews", "embed 12 > recursive 3 7 2 3 > recursive 2 5 1 1 > globalavg"),
  image_recent: chain("cifar10", "conv 8 s2 > areaattention 10 2 4 > areaattention 66 1 1 > pool > patches 2 24 > vit5 2 3 20 3 > jit 1 2 18 > mambavision 3 > globalavg"),
  image_drawn: chain("fashion", "patches 7 16 > vit5 1 2 9 0 > unpatch 7 > rebuild"),
  text_third_parts: chain("text", "embed 12 > tcn 10 2 > tcn 10 4 2 > s4d 3 > hyena > shortconv > shortconv 4 > mamba2 3 5 > rwkv 2 > channelmix 7", { size: 21 }),
  text_norms: chain("text", "embed 12 > olmoattention 3 1 > olmoffn 14 > qwenattention 2 1 > sharedattention 2 2", { size: 21 }),
  series_third: chain("waves", "dense 8 > s4d 4 > hyena > tcn 9 1 > rwkv 3 > globalmax"),
  image_add: wired("add", "Add", "", { id: "digits" }, [["a", "Conv2d", { filters: 4 }], ["b", "Conv2d", { filters: 4 }], ["sum", "Add"], ["flat", "Flatten"]], ["input>a>b>sum>flat>output", "a>sum"]).build(),
  image_patches: chain("cifar10", "conv 5 > patches 5 6 > gpt 1 2 8 > flatten"),
  folder_cnn: chain("images", "conv 4 > pool 4 > globalavg", { channels: 1, size: 32, classNames: ["cat", "dog", "owl"] }),
  text_frontier: chain("text", "embed 12 > dsmla 3 5 6 > dsa 2 4 7 16 > dsa 3 90 5 18 > nsa 3 1 4 2 3 > nsa 2 2 6 9 1 > deepnorm 2 3 11 > glmattention 3 1", { size: 21 }),
  image_backbones: chain("cifar10", "conv 7 s2 > res2net 11 1 3 > res2net 11 1 3 > res2net 20 2 8 > sknet 12 1 3 > sknet 12 1 2 4 > sknet 9 2 1 3 > eca 9 > eca 13 2 > ecabottleneck 18 > ecabottleneck 18 > ecabottleneck 7 2"),
  image_backbones_far: chain("cifar10", "conv 11 s3 > coordattention 11 2 > coordattention 14 7 2 > replk 9 > foldedreplk 7 > van 3 > inceptionnext 7 3 > inceptionnext 15 1 > nonlocal > fullnonlocal > universal 14 2 3 5 > universal 9 3 5 0 2 > universal 9 1 0 0 > universal 10 2 0 3 2 > globalmax"),
  image_pictures: chain("cifar10", "segformer 10 2 3 1 2 5 > segformer 9 3 1 2 1 > siluinverted 12 2 3 1 > mobilevit 6 3 7 1 4 > mobilevit 8 2 5 2 1 > restormer 3 2 > restormer 1 1 > residualgroup 2 5 > codebook 7 > patches 4 12 > talkingheads 3 7 > talkingheads 1 5 > latentreader 5 6 3 1 3 > latentreader 3 8 2 2 1 > classattention 1 2 9"),
  image_gate: wired("gate", "Gate", "", { id: "digits" }, [["fine", "Conv2d", { filters: 5 }], ["pool", "MaxPool2d", { size: 4, stride: 4 }], ["deep", "Conv2d", { filters: 7 }], ["gate", "AttentionGate", { inner: 3 }], ["same", "AttentionGate", { inner: 2 }], ["end", "GlobalAvgPool"]], ["input>fine>pool>deep>gate>same>end>output", "fine>gate", "fine>same"]).build(),
  text_look_back: chain("text", "embed 12 > alibi 3 > alibi 6 > sparseattention 3 5 > stridedattention 2 4 > longformer 1 3 2 > performer 3 7 > performer 2 9 > primer 2 > squaredffn 7 > sphereattention 3 > sphereffn 5 > aft 4 3 > aft 0 2 > rmsnorm", { size: 21 }),
  text_look_ahead: chain("reviews", "embed 12 > linformer 3 5 > linformer 2 1 > albert 3 2 7 > albert 1 3 9 > globalavg"),
  series_look_back: chain("waves", "dense 8 > alibi 2 > sparseattention 1 6 > aft 50 5 > linformer 4 3 > sphereattention 2 > globalavg"),
  text_memory_blocks: chain("text", "embed 12 > mingru > minlstm > lru 5 > qrnn 9 3 > qrnn 10 1 > rwkv4 7 > hungryhippo 3 2 > hungryhippo 2 1 > productmemory 3 6 5 4 > productmemory 1 2 1 1 > maxout 7 3 > maxout 6 1 > firstsine 9 4 > sine 5 30", { size: 21 }),
  reviews_attention_pool: chain("reviews", "embed 6 > qrnn 7 2 > attentionpool 5"),
  points_waves: chain("spiral", "firstsine 9 5 > sine 7 > maxout 5 2"),
  image_capsules: chain("cifar10", "conv 12 5x5 s2 > capsules 5 7 4 3 > attentionpool 3"),
  image_capsules_once: chain("fashion", "conv 6 5x5 s2 pad0 > capsules 3 4 3 1 > flatten"),
  image_classics: chain("cifar10", "conv 7 > unireplk 3 > unireplk 7 > unireplk 9 > unireplk 11 > allres 5 4 1 1 > highres 3 3 1 2 > highres 4 2 2 1 > unireplk 13 > unireplk 15 > unireplk 17 > normfree 11 1 2 3 > normfree 11 2 1 2 > normfree 9 2 3 64"),
  image_classics_odd: chain("digits", "conv 6 5x5 s2 pad1 > normfree 12 1 2 4 > normfree 4 3 1 1 > unireplk 13"),
  image_mobiles: chain("cifar10", "conv 7 > separableunit 9 > separableunit 11 2 > separableunit 11 3 > mobileone 11 1 > mobileone 11 3 > mobileone 14 2 2 > mobileone 12 1 2 > partialconv 4 2 > partialconv 3 1 > partialconv 1 3"),
  image_mobiles_odd: chain("digits", "conv 9 > partialconv 9 2 > repvit 9 > squeezerepvit 9 > repvit 35 2 > squeezerepvit 35 > squeezerepvit 13 3 > repvit 10 > globalavg"),
  image_segment: chain("cifar10", "conv 7 3x3 s2 pad0 > aspp 9 2 > lightaspp 10 1 > lightaspp 5 7 > nestedu 6 3 6 > nestedu 6 4 2 > nestedu 11 5 3 > gapnestedu 8 3 4 > gapnestedu 8 2 2 > segnext 3 > segnext 1 > globalavg"),
  detect_yolo_blocks: chain("shapes", "crossstage 7 2 > crossstage 6 1 > decoupledhead 5 1 > mpdown 9 > elan 11 5 1 > elan 8 6 2 > elanneck 9 7 2 > adown 7 > adown 10 > gelan 9 10 2 > gelan 12 6 > c2fcib 11 2 > scdown 9 1 > scdown 6 2"),
  detect_yolo_odd: wired("odd", "Odd", "", { id: "digits" }, [["a", "Conv2d", { filters: 5 }], ["b", "TwoWayDown", { filters: 7, style: "full" }], ["c", "MaxPool2d", { size: 2, stride: 2 }], ["d", "TwoWayDown", { filters: 9, style: "split" }], ["e", "InvertedCSP", { filters: 7, depth: 1, wide: false }], ["f", "CrossStageBlock", { filters: 5, depth: 1, add: false }], ["g", "GlobalAvgPool"]], ["input>a>b>c>d>e>f>g>output"]).build(),
  image_generate: chain("cifar10", "conv 9 s3 pad0 > diffusionblock 6 3 > diffusionlook 6 2 > diffusionlook 10 1 > diffusionblock 10 5 > conv 5 1x1 > fsq 4096 > conv 6 1x1 > fsq 65536 > variational 7 0.01 > patches 2 12 > maskedencoder 2 3 7 0.6 10 > longskip 5 2 9 > longskip 1 5 4 > plainvit 2 1 6 > globalavg > variational 5 0"),
  image_rounded: chain("digits", "conv 3 > fsq 256 > conv 4 > fsq 1024 > conv 5 > fsq 16384 > flatten > dense 9 > variational 3 > rebuild"),
};
