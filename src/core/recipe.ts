import { resolveData } from "./datasets";
import { analyze, autoFix, layout, makeEdge, makeNode, sourcesOf } from "./graph";
import { LAYERS, cleanParams } from "./layers";
import type { DataConfig, LayerType, NetNode, Params, Project } from "./types";

/**
 * Recipes: describe a network in a line of text.
 *   conv 32 > relu > pool > dense 128 > dropout 0.3
 */

type Word = { type: LayerType; /** settings filled by plain numbers, in order */ numbers: string[]; preset?: Params };

const WORDS: Record<string, Word> = {};
const word = (names: string, type: LayerType, numbers: string[] = [], preset?: Params) => {
  for (const name of names.split(" ")) WORDS[name] = { type, numbers, preset };
};
word("conv conv2d convolution", "Conv2d", ["filters", "kernel"]);
word("residual resblock res", "ResidualBlock", ["filters", "stride"]);
word("bottleneck", "ResidualBlock", ["filters", "stride"], { style: "bottleneck" });
word("resnext", "ResidualBlock", ["filters", "stride", "groups"], { style: "bottleneck", narrow: 2, groups: 8 });
word("widebottleneck", "ResidualBlock", ["filters", "stride"], { style: "bottleneck", narrow: 2 });
word("preact wideresidual", "ResidualBlock", ["filters", "stride"], { style: "preact" });
word("regnet", "ResidualBlock", ["filters", "stride", "groups"], { style: "regnet", squeeze: true });
word("cbamresidual", "ResidualBlock", ["filters", "stride"], { cbam: true });
word("cbam", "CBAM", ["ratio"]);
word("ghost", "GhostUnit", ["filters", "inner", "kernel", "stride"]);
word("seghost", "GhostUnit", ["filters", "inner", "kernel", "stride"], { squeeze: true });
word("repvgg", "RepVGGBlock", ["filters", "stride"]);
word("focal", "FocalBlock", ["levels"]);
word("nafblock naf", "NAFBlock");
word("star starblock", "StarBlock", ["ratio"]);
word("pixelshuffle", "PixelShuffle", ["scale"]);
word("tcn temporal", "TemporalBlock", ["filters", "dilation", "kernel"]);
word("s4d statespace", "StateSpace", ["waves"]);
word("hyena", "Hyena");
word("shortconv lfm", "ShortConv", ["kernel"]);
word("mamba2", "Mamba2", ["heads", "state"]);
word("timemix rwkv", "RWKVTime", ["heads"]);
word("channelmix", "RWKVChannel", ["inner"]);
word("c2psa cspattention", "AttentionCSP", ["depth"]);
word("highway", "Highway");
word("kan", "KAN", ["units", "grid"]);
word("fourier fnet", "FourierMix");
word("gmlp", "GatedMLP", ["inner"]);
word("causalgmlp", "GatedMLP", ["inner"], { causal: true });
word("wavenet", "WaveNetBlock", ["dilation", "kernel"]);
word("fire", "FireModule", ["squeeze", "one", "three"]);
word("xception", "XceptionBlock", ["filters", "layers", "stride"]);
word("shuffle", "ShuffleUnit", ["filters", "stride"]);
word("convmixer", "ConvMixerBlock", ["kernel"]);
word("poolformer", "PoolFormerBlock", ["ratio"]);
word("seresidual", "ResidualBlock", ["filters", "stride"], { squeeze: true });
word("inverted invertedresidual", "InvertedResidual", ["filters", "expand", "kernel", "stride"]);
word("mbconv", "InvertedResidual", ["filters", "expand", "kernel", "stride"], { act: "silu", squeeze: true });
word("fusedmbconv", "InvertedResidual", ["filters", "expand", "kernel", "stride"], { act: "silu", fused: true });
word("squeeze se squeezeexcite", "SqueezeExcite", ["ratio"]);
word("inception", "Inception", ["one", "reduce3", "three", "reduce5", "five", "pool"]);
word("denseblock", "DenseBlock", ["layers", "growth"]);
word("convnext convnextv2", "ConvNeXtBlock", ["kernel"]);
word("convnextv1", "ConvNeXtBlock", ["kernel"], { version: "1" });
word("merge patchmerge", "PatchMerge", ["filters"]);
word("swin", "SwinBlock", ["heads", "window"]);
word("shiftedswin", "SwinBlock", ["heads", "window"], { shift: true });
word("gridswin", "SwinBlock", ["heads", "window"], { grid: true });
word("upconv convtranspose deconv", "UpConv", ["filters", "scale"]);
word("lrn localnorm", "LocalNorm");
word("noise", "Noise", ["amount"]);
word("mixer", "MixerBlock", ["tokens", "channels"]);
word("rotary rope gqa", "GroupedAttention", ["heads", "groups"]);
word("gatedrotary", "GroupedAttention", ["heads", "groups"], { gate: true });
word("localrotary", "GroupedAttention", ["heads", "groups", "window"]);
word("gemmaattention", "GroupedAttention", ["heads", "groups", "window"], { level: true, after: true });
word("olmoattention", "GroupedAttention", ["heads", "groups"], { level: true, after: true, before: false });
word("qwenattention", "GroupedAttention", ["heads", "groups"], { level: true });
word("sharedattention", "GroupedAttention", ["heads", "groups"], { rotary: false });
word("bitrotary", "GroupedAttention", ["heads", "groups"], { ternary: true });
word("retention retnet", "Retention", ["heads"]);
word("diffattention", "DiffAttention", ["heads", "depth"]);
word("griffin rglru hawk", "GriffinBlock", ["blocks"]);
word("xlstm mlstm", "MatrixLSTM", ["heads"]);
word("mamba", "Mamba", ["expand", "state"]);
word("bimamba visionmamba", "Mamba", ["expand", "state"], { both: true });
word("convblock cbs", "ConvBlock", ["filters", "kernel", "stride"]);
word("depthwise sepconv separable", "DepthwiseConv", ["filters", "kernel", "stride"]);
word("csp c2f c3 c3k2", "CSPBlock", ["filters", "depth"]);
word("sppf spp pyramid", "PyramidPool");
word("upsample up", "Upsample", ["scale"]);
word("patches patch", "PatchEmbed", ["size", "dim"]);
word("conv1d", "Conv1d", ["filters", "kernel"]);
word("pool maxpool maxpool2d", "MaxPool2d", ["size"]);
word("avgpool avgpool2d averagepool", "AvgPool2d", ["size"]);
word("globalavg globalpool globalavgpool gap average", "GlobalAvgPool");
word("globalmax globalmaxpool", "GlobalMaxPool");
word("match", "Match");
word("exclusive xsa", "GroupedAttention", ["heads", "groups"], { exclusive: true });
word("deltaproduct", "DeltaNet", ["heads", "writes"], { writes: 2 });
word("gateddeltaproduct", "GatedDeltaNet", ["heads", "writes"], { writes: 2 });
word("canon", "Canon", ["kernel"]);
word("mamba3", "Mamba3", ["heads", "state"]);
word("csa compressedattention", "CompressedAttention", ["heads", "block", "recent"]);
word("hca", "CompressedAttention", ["heads", "block", "recent"], { overlap: false, block: 16 });
word("hyperconnections mhc", "HyperStreams", ["layers", "heads", "inner"]);
word("ihc", "HyperStreams", ["layers", "heads", "inner"], { mix: false });
word("looped ouro", "LoopedTransformer", ["loops", "layers", "heads", "inner"]);
word("recursive trm", "RecursiveReasoner", ["heads", "inner", "think", "rounds"]);
word("vit5 modernvit", "PictureTransformer", ["layers", "heads", "inner", "registers"]);
word("jit", "PictureTransformer", ["layers", "heads", "inner"], { style: "swiglu", registers: 0, quiet: false });
word("unpatch unpatches", "Unpatchify", ["size"]);
word("mambavision", "MambaVisionMixer", ["state"]);
word("areaattention a2c2f", "AreaAttention", ["filters", "depth", "areas"]);
word("laststep", "LastStep");
word("rotarylatent dsmla", "RotaryLatentAttention", ["heads", "latent", "size"]);
word("dsa", "RotaryLatentAttention", ["heads", "pick", "latent", "size"], { pick: 16 });
word("nsa", "NativeSparseAttention", ["heads", "groups", "block", "keep", "recent"]);
word("deepnorm", "DeepNormStack", ["layers", "heads", "inner"]);
word("glmattention halfrotary", "GroupedAttention", ["heads", "groups"], { partial: true, level: true });
word("res2net", "Res2NetBlock", ["filters", "stride", "parts"]);
word("selectivekernel sknet", "SelectiveKernel", ["filters", "stride", "groups", "paths"]);
word("eca ecanet", "ECABlock", ["filters", "stride"]);
word("ecabottleneck", "ECABlock", ["filters", "stride"], { style: "bottleneck" });
word("coordattention coordinate", "CoordBlock", ["filters", "expand", "stride"]);
word("replk replknet", "RepLKBlock", ["kernel"]);
word("foldedreplk", "RepLKBlock", ["kernel"], { small: false });
word("van lka largekernel", "LargeKernelAttention", ["ratio"]);
word("inceptionnext", "InceptionNeXtBlock", ["band", "ratio"]);
word("universal uib", "UniversalBottleneck", ["filters", "expand", "start", "middle", "stride"]);
word("nonlocal", "NonLocal");
word("fullnonlocal", "NonLocal", [], { fewer: false });
word("segformer", "SegFormerStage", ["filters", "heads", "shrink", "layers", "stride", "kernel"]);
word("talkingheads", "TalkingHeads", ["heads", "inner"]);
word("classattention", "ClassAttention", ["layers", "heads", "inner"]);
word("mobilevit", "MobileViTBlock", ["dim", "heads", "inner", "layers", "patch"]);
word("siluinverted", "InvertedResidual", ["filters", "expand", "kernel", "stride"], { act: "silu" });
word("attentiongate", "AttentionGate", ["inner"]);
word("codebook vq", "Codebook", ["codes"]);
word("residualgroup rcan", "ResidualGroup", ["blocks", "ratio"]);
word("restormer", "RestormerBlock", ["heads", "layers"]);
word("latentreader perceiver", "LatentReader", ["latents", "dim", "heads", "layers", "rounds"]);
word("alibi", "AlibiAttention", ["heads"]);
word("sparseattention", "SparseAttention", ["heads", "near"]);
word("stridedattention", "SparseAttention", ["heads", "near"], { pattern: "strides" });
word("longformer slidingwindow", "SparseAttention", ["heads", "near", "gap"], { pattern: "window" });
word("performer favor", "PerformerAttention", ["heads", "features"]);
word("linformer", "LinformerAttention", ["heads", "kept"]);
word("primer", "PrimerAttention", ["heads"]);
word("squaredffn squaredrelu", "SquaredFeedForward", ["inner"]);
word("sphereattention", "SphereAttention", ["heads"]);
word("sphereffn", "SphereFeedForward", ["inner"]);
word("albert sharedtransformer", "SharedEncoder", ["rounds", "heads", "inner"]);
word("aft attentionfree", "AttentionFree", ["window", "size"]);
word("mingru minimalrnn", "MinimalRNN");
word("minlstm", "MinimalRNN", [], { kind: "lstm" });
word("lru linearrecurrent", "LinearRecurrent", ["state"]);
word("qrnn quasirnn", "QuasiRNN", ["units", "kernel"]);
word("rwkv4", "RWKV4Block", ["inner"]);
word("hungryhippo hippo", "HungryHippo", ["waves", "shift"]);
word("attentionpool attentionpooling", "AttentionPooling", ["size"]);
word("productmemory productkeys", "ProductMemory", ["heads", "side", "size", "read"]);
word("maxout", "Maxout", ["units", "pieces"]);
word("sine siren", "SineDense", ["units", "speed"]);
word("firstsine", "SineDense", ["units", "speed"], { first: true });
word("capsules capsule", "CapsuleRouting", ["wholes", "detail", "size", "rounds"]);
word("normfree nfnet", "NormFreeStage", ["filters", "layers", "stride", "share"]);
word("highres hrnet", "HighResolution", ["width", "branches", "blocks", "rounds"]);
word("allres", "HighResolution", ["width", "branches", "blocks", "rounds"], { every: true });
word("unireplk", "UniRepLKBlock", ["kernel"]);
word("separableunit mobilenetv1", "SeparableUnit", ["filters", "stride"]);
word("mobileone", "MobileOneBlock", ["filters", "copies", "stride"]);
word("partialconv fasternet", "PartialConvBlock", ["share", "ratio"]);
word("repvit", "RepViTBlock", ["filters", "stride"]);
word("squeezerepvit", "RepViTBlock", ["filters", "stride"], { squeeze: true });
word("aspp atrouspyramid", "AtrousPyramid", ["filters", "gap"], { light: false });
word("lightaspp", "AtrousPyramid", ["filters", "gap"], { light: true });
word("nestedu", "NestedUBlock", ["filters", "inner", "levels"], { gaps: false });
word("gapnestedu", "NestedUBlock", ["filters", "inner", "levels"], { gaps: true });
word("segnext stripattention", "StripAttention", ["ratio"]);
word("crossstage csplayer", "CrossStageBlock", ["filters", "depth"]);
word("decoupledhead", "DecoupledHead", ["filters", "depth"]);
word("elan", "ELANBlock", ["filters", "inner", "rounds"]);
word("elanneck", "ELANBlock", ["filters", "inner", "rounds"], { style: "neck" });
word("mpdown", "TwoWayDown", ["filters"], { style: "full" });
word("adown", "TwoWayDown", ["filters"], { style: "split" });
word("gelan", "GELANBlock", ["filters", "inner", "depth"]);
word("invertedcsp c2fcib", "InvertedCSP", ["filters", "depth"]);
word("scdown", "SeparateDown", ["filters", "stride"]);
word("variational vae", "GaussianSample", ["size", "pull"]);
word("finitescalar fsq", "FiniteScalar", ["codes"]);
word("maskedencoder mae", "MaskedEncoder", ["layers", "heads", "inner", "hide", "size"]);
word("longskip uvit", "LongSkipTransformer", ["layers", "heads", "inner"]);
word("plainvit", "LongSkipTransformer", ["layers", "heads", "inner"], { far: false });
word("diffusionblock ddpm", "DiffusionBlock", ["filters", "groups"]);
word("diffusionlook", "DiffusionBlock", ["filters", "groups"], { look: true });
word("pvt", "PVTStage", ["filters", "heads", "shrink", "layers", "patch", "ratio"]);
word("cvt", "CvTStage", ["filters", "heads", "layers", "stride", "kernel", "skip"]);
word("cswin", "CSWinStage", ["filters", "heads", "stripe", "layers", "stride", "kernel"]);
word("davit", "DaViTStage", ["filters", "heads", "window", "layers", "stride", "kernel"]);
word("botnet botblock", "BoTBlock", ["filters", "stride", "heads"]);
word("convtokens convtokenizer", "ConvTokenizer", ["dim", "layers", "kernel", "inner"]);
word("sequencepool seqpool", "SequencePool");
word("efficientvit", "MultiScaleLinearBlock", ["heads", "near", "ratio"]);
word("uniformer", "UniFormerBlock", ["heads", "ratio"]);
word("nearuniformer", "UniFormerBlock", ["ratio"], { look: "near" });
word("involution", "InvolutionLayer", ["kernel", "group"]);
word("rednet", "RedNetBlock", ["filters", "stride", "kernel", "group"]);
word("resnest splitattention", "SplitAttentionBlock", ["filters", "stride", "paths"]);
word("odconv omnidimensional", "OmniBlock", ["filters", "stride", "banks"]);
word("internimage deformable dcnv3", "DeformableBlock", ["groups", "ratio"]);
word("resmlp", "ResMLPBlock", ["ratio"]);
word("globalfilter gfnet", "GlobalFilterBlock", ["ratio"]);
word("spatialshift", "SpatialShiftBlock", ["ratio"]);
word("hornet recursivegate", "RecursiveGateBlock", ["order", "kernel"]);
word("conformer", "ConformerBlock", ["heads", "inner", "kernel"]);
word("ebranchformer branchformer", "EBranchformerBlock", ["heads", "inner", "gate", "kernel"]);
word("whisper whisperencoder", "WhisperEncoder", ["layers", "heads"]);
word("speakerblock ecapa", "SpeakerBlock", ["dilation", "groups", "kernel", "squeeze"]);
word("statspool statisticspooling", "StatisticsPooling", ["size"]);
word("headwiselstm densemlstm", "HeadwiseLSTM", ["heads"]);
word("srupp attentivesru", "AttentiveSRU", ["inner"], { attend: true });
word("sru", "AttentiveSRU", ["inner"], { attend: false });
word("linoss oscillators", "OscillatorBank", ["state"]);
word("cfc closedform", "ClosedFormRNN", ["units", "inner", "gap"]);
word("deberta disentangled", "DisentangledEncoder", ["layers", "heads", "inner", "reach"]);
word("funnel", "FunnelBlock", ["layers", "heads", "inner", "shrink"]);
word("nystrom nystromformer", "NystromAttention", ["heads", "landmarks", "kernel"]);
word("modernbert", "ModernBertLayer", ["heads", "inner", "reach"]);
word("palm parallelblock", "PalmBlock", ["heads", "inner"]);
word("softcapped cappedattention", "CappedAttention", ["heads", "groups", "size", "window", "cap"]);
word("switchexperts", "SwitchExperts", ["experts", "inner"]);
word("depthrouter mixtureofdepths", "DepthRouter", ["heads", "inner", "keep"]);
word("chunkedattention llama4attention", "ChunkedAttention", ["heads", "groups", "chunk"]);
word("sharedkey mfa", "SharedKeyAttention", ["heads", "size", "query"]);
word("sigmoidexperts llama4experts", "SigmoidExperts", ["experts", "active", "inner"]);
word("trinityexperts", "SigmoidExperts", ["experts", "active", "inner"], { even: true, after: true });
word("trinitylocal", "GroupedAttention", ["heads", "groups", "window"], { gate: true, after: true });
word("trinityglobal", "GroupedAttention", ["heads", "groups"], { gate: true, after: true, rotary: false });
word("trinityffn", "FeedForward", ["inner"], { style: "swiglu", after: true });
word("perlayerinput perlayerembedding", "PerLayerInput", ["size"]);
word("transformerxl", "TransformerXLBlock", ["heads", "inner", "segment"]);
word("infini infiniattention", "InfiniAttention", ["heads", "segment"]);
word("infinilinear", "InfiniAttention", ["heads", "segment"], { delta: false });
word("tttlinear testtimelinear", "TestTimeLinear", ["heads", "batch"]);
word("memoryhops memn2n", "MemoryHops", ["size", "hops", "slots"]);
word("s5block", "S5Block", ["state"]);
word("mega", "MegaBlock", ["inner", "size", "waves"]);
word("hgrn2 flooredmemory", "FlooredMemory", ["heads", "floor"]);
word("rwkv6 finch", "FinchBlock", ["heads", "inner", "rank"]);
word("featurecross dcn", "FeatureCross", ["layers", "rank"]);
word("featuretokens", "FeatureTokens", ["size"]);
word("columntransformer fttransformer", "FeatureTransformer", ["layers", "heads", "inner"]);
word("sharedensemble tabm", "SharedEnsemble", ["copies", "units", "layers"]);
word("wavefeatures pbld", "WaveFeatures", ["waves", "size"]);
word("scaleddense realmlp", "ScaledDense", ["units"]);
word("dialdense", "ScaledDense", ["units"], { dial: true });
word("mishdense", "ScaledDense", ["units"], { bend: "mish" });
word("patchtst", "PatchSeries", ["size", "stride", "dim", "heads", "layers", "inner"]);
word("itransformer", "SignalAttention", ["dim", "heads", "layers", "inner"]);
word("tsmixer", "SeriesMixer", ["inner"]);
word("nbeats", "ResidualForecast", ["units", "blocks", "horizon"]);
word("dlinear", "SplitLinear", ["horizon", "window"]);
word("duelinghead dueling", "DuelingHead", ["units"]);
word("impalastage impala", "ImpalaStage", ["filters", "blocks"]);
word("softslotexperts slotexperts", "SoftSlotExperts", ["experts", "slots", "inner"]);
word("runningnorm rsnorm", "RunningNorm");
word("simbablock simba", "SimbaBlock", ["expand"]);
word("spherestart ontosphere", "UnitSphereStart", ["units", "shift"]);
word("simbav2block simbav2", "SimbaV2Block", ["expand", "depth"]);
word("gtrxl gatedtransformer", "GatedTransformerXL", ["heads", "size", "inner"]);
word("plaintransformerxl", "GatedTransformerXL", ["heads", "size", "inner"], { gate: false });
word("trajectory decisiontransformer", "TrajectoryTransformer", ["width", "actions", "layers", "heads"]);
word("latentdense", "LatentDense", ["units"]);
word("simnorm", "LatentDense", ["units", "group"], { ending: "simnorm" });
word("imagine imaginedsteps", "ImaginedSteps", ["steps", "inner", "actions", "group"]);
word("tokenlearner", "TokenLearner", ["tokens", "inner"]);
word("filmconv film", "FilmConv1d", ["filters", "kernel"]);
word("upconv1d", "UpConv1d", ["filters"]);
word("actionqueries actionchunk", "ActionQueries", ["steps", "layers", "heads", "inner"]);
word("probepool maphead", "ProbePool", ["heads"]);
word("querypool attentionalpooler", "QueryPool", ["queries", "heads"]);
word("queryformer qformer", "QueryFormer", ["queries", "layers", "heads"]);
word("closestmatch lateinteraction", "ClosestMatch", []);
word("fno fourieroperator", "FourierOperator", ["modes"]);
word("transolver sliceattention", "SliceAttention", ["heads", "slices", "ratio"]);
word("vig visiongraph", "VisionGraphBlock", ["neighbors", "gap", "ratio"]);
word("picturepoints", "PicturePoints", ["points"]);
word("isab inducedset", "InducedSetAttention", ["dim", "heads", "inducing"]);
word("setpool pma", "AttentionSetPool", ["seeds", "heads"]);
word("dinov2 dino", "SelfTaughtTransformer", ["layers", "heads", "inner", "spare"]);
word("dinov3", "SelfTaughtTransformer", ["layers", "heads", "inner", "spare"], { rotary: true });
word("gateddino", "SelfTaughtTransformer", ["layers", "heads", "inner", "spare"], { style: "swiglu" });
word("gateddinov3", "SelfTaughtTransformer", ["layers", "heads", "inner", "spare"], { style: "swiglu", rotary: true });
word("eva02 eva", "EvaTransformer", ["layers", "heads", "inner"]);
word("smalleva", "EvaTransformer", ["layers", "heads", "inner"], { level: false });
word("hiera", "HieraBlock", ["filters", "heads", "window"]);
word("halfhiera", "HieraBlock", ["filters", "heads", "window"], { shrink: true });
word("tiledposition windowposition", "TiledPosition", ["window", "coarse"]);
word("fluxblock singlestream", "ParallelStream", ["layers", "heads", "inner"]);
word("sanablock sana", "SanaBlock", ["layers", "heads", "inner"]);
word("spacetochannel dcdown", "SpaceToChannelDown", ["filters", "factor"]);
word("channeltospace dcup", "ChannelToSpaceUp", ["filters", "factor"]);
word("titokencoder titok", "TiTokEncoder", ["tokens", "codes", "size", "layers", "heads", "inner"]);
word("titokdecoder", "TiTokDecoder", ["tiles", "dim", "layers", "heads", "inner"]);
word("aifi mapencoder", "MapEncoder", ["heads", "ff"]);
word("repcsp cspreplayer", "RepCSPBlock", ["filters", "depth"]);
word("narrowrepcsp", "RepCSPBlock", ["filters", "depth"], { narrow: true });
word("cspnext rtmblock", "CSPNeXtBlock", ["filters", "depth"]);
word("plaincspnext", "CSPNeXtBlock", ["filters", "depth"], { skip: false });
word("hyperace hypergraph", "HypergraphBlock", ["filters", "edges", "depth"]);
word("spacetime genielayers", "SpaceTimeTransformer", ["layers", "heads", "inner", "frames"]);
word("plainspacetime", "SpaceTimeTransformer", ["layers", "heads", "inner", "frames"], { level: false });
word("framepredictor", "FramePredictor", ["layers", "heads", "size", "inner", "frames"]);
word("videorotary", "VideoRotary", ["layers", "heads", "inner", "frames", "columns"]);
word("twoexperts", "TwoExperts", ["moves", "small", "heads", "inner", "smallInner", "layers"]);
word("lookplan", "LookThenPlan", ["moves", "dim", "heads", "inner", "layers"]);
word("moba", "MixtureOfBlocks", ["heads", "groups", "block", "pick"]);
word("tpa", "TensorProductAttention", ["heads", "ask", "keep"]);
word("fox forgetting", "ForgettingAttention", ["heads"]);
word("foxllama", "ForgettingAttention", ["heads"], { pro: false });
word("powerretention brumby", "PowerRetention", ["heads", "groups"]);
word("letterpatches", "LetterPatches", ["size"]);
word("patchestoletters", "PatchesToLetters", ["size", "features"]);
word("patchlocal insidepatches", "PatchLocalAttention", ["heads", "size"]);
word("lettergrams", "LetterGrams", ["dim", "longest", "rows"]);
word("letterstowords", "WordPatches", ["heads", "pieces"]);
word("wordstoletters", "WordsToLetters", ["heads", "pieces"]);
word("dynamicchunks hnet", "DynamicChunks", ["layers", "heads", "inner"]);
word("dyt dynamictanh", "DynamicTanh", ["start"]);
word("tanhtransformer dytlayer", "TanhTransformer", ["heads", "inner", "start"]);
word("recursions mor", "MixtureOfRecursions", ["rounds", "layers", "heads", "inner"]);
word("thought ctm", "ThoughtMachine", ["ticks", "neurons", "memory", "pairs", "width", "heads"]);
word("seriespatches", "SeriesPatches", ["size", "dim", "inner"]);
word("wholepatches", "SeriesPatches", ["size", "dim", "inner"], { scale: "whole", inner: 0 });
word("spikepatches", "SeriesPatches", ["size", "dim", "inner"], { scale: "arcsinh", act: "relu" });
word("timesfm timesblock", "TimesBlock", ["heads", "inner"]);
word("groupseries chronos", "GroupSeriesBlock", ["heads", "series", "inner"]);
word("adaptivemixer ttm", "AdaptivePatchMixer", ["pieces", "layers"]);
word("flatten", "Flatten");
word("reshape", "Reshape", ["channels", "height", "width"]);
word("dense linear fc", "Linear", ["units"]);
word("embedding embed", "Embedding", ["dim"]);
word("position positional posenc", "PositionalEncoding");
word("lstm", "LSTM", ["hidden", "layers"]);
word("bilstm", "LSTM", ["hidden", "layers"], { bidirectional: true });
word("gru", "GRU", ["hidden", "layers"]);
word("bigru", "GRU", ["hidden", "layers"], { bidirectional: true });
word("attention selfattention", "MultiheadAttention", ["heads"]);
word("transformer encoder bert", "TransformerEncoder", ["layers", "heads", "ff"]);
word("gpt decoder causal", "TransformerDecoder", ["layers", "heads", "ff"]);
word("learnedposition learnedpos", "LearnedPosition");
word("rmsnorm rms", "RMSNorm");
word("causalattention gpt2attention", "CausalAttention", ["heads"]);
word("linearattention", "LinearAttention", ["heads"]);
word("deltanet", "DeltaNet", ["heads"]);
word("gateddeltanet gateddelta", "GatedDeltaNet", ["heads"]);
word("kda kimidelta", "KimiDelta", ["heads"]);
word("mla", "LatentAttention", ["heads", "latent"], { gate: false });
word("gatedmla latentattention", "LatentAttention", ["heads", "latent"]);
word("feedforward ffn mlp", "FeedForward", ["inner"]);
word("swiglu", "FeedForward", ["inner"], { style: "swiglu" });
word("geglu", "FeedForward", ["inner"], { style: "geglu" });
word("gemmaffn", "FeedForward", ["inner"], { style: "geglu", after: true });
word("olmoffn", "FeedForward", ["inner"], { style: "swiglu", after: true, before: false });
word("bitswiglu", "FeedForward", ["inner"], { style: "swiglu", ternary: true });
word("situglu", "FeedForward", ["inner"], { style: "situ" });
word("moe experts", "MixtureOfExperts", ["experts", "active", "inner"], { style: "swiglu", latent: 0 });
word("mixtral", "MixtureOfExperts", ["experts", "active", "inner"], { style: "swiglu", latent: 0, shared: false });
word("latentmoe situmoe", "MixtureOfExperts", ["experts", "active", "latent", "inner"]);
word("relu", "ReLU");
word("leakyrelu leaky", "LeakyReLU", ["slope"]);
word("gelu", "GELU");
word("silu swish", "SiLU");
word("situ", "SiTU");
word("sigmoid", "Sigmoid");
word("tanh", "Tanh");
word("softmax", "Softmax");
word("dropout drop", "Dropout", ["p"]);
word("batchnorm bn norm batchnorm1d batchnorm2d", "BatchNorm");
word("layernorm ln", "LayerNorm");
word("loop", "LoopBlock", ["repeats"]);

export const RECIPE_WORDS = ["conv", "pool", "dense", "relu", "dropout", "batchnorm", "globalavg", "globalmax", "laststep", "flatten", "lstm", "gru", "attention", "transformer", "gpt", "patches", "convblock", "csp", "sppf", "upsample", "depthwise", "residual", "inverted", "mbconv", "inception", "denseblock", "convnext", "swin", "upconv", "mixer", "vit5", "unpatch", "mambavision", "areaattention", "recursive", "resnext", "fire", "xception", "shuffle", "convmixer", "poolformer", "regnet", "cbam", "ghost", "repvgg", "focal", "naf", "star", "pixelshuffle", "highway", "kan", "gmlp", "fourier", "wavenet", "tcn", "s4d", "hyena", "shortconv", "rotary", "mamba", "mamba2", "mamba3", "rwkv", "channelmix", "retention", "griffin", "xlstm", "diffattention", "causalattention", "linearattention", "deltanet", "deltaproduct", "gateddelta", "kda", "mla", "exclusive", "csa", "canon", "mhc", "looped", "ffn", "swiglu", "moe", "loop"];

export type Recipe = { layers: Array<{ type: LayerType; params: Params }>; unknown: string[]; goal: "classify" | "rebuild" };

export function parseRecipe(text: string): Recipe {
  const layers: Recipe["layers"] = [];
  const unknown: string[] = [];
  let goal: Recipe["goal"] = "classify";
  let current: { word: Word; used: number; params: Params } | null = null;
  const close = () => {
    if (!current) return;
    const { type, preset } = current.word;
    const params = { ...LAYERS[type].defaults, ...preset, ...current.params };
    // Keep the image size unless padding was asked for.
    if ((type === "Conv2d" || type === "Conv1d") && !("padding" in current.params)) params.padding = Math.floor(Number(params.kernel) / 2);
    if ("stride" in params && type.endsWith("Pool2d") && !("stride" in current.params)) params.stride = params.size;
    layers.push({ type, params: cleanParams(type, params) });
    current = null;
  };

  const cleaned = text.toLowerCase().replace(/global (average|avg)( ?pool(ing)?)?/g, "globalavg").replace(/global max( ?pool(ing)?)?/g, "globalmax").replace(/(batch|layer) norm/g, "$1norm").replace(/max pool/g, "maxpool").replace(/(average|avg) pool/g, "avgpool").replace(/leaky relu/g, "leakyrelu");
  for (const token of cleaned.split(/[\s,>→|()=]+/).filter(Boolean)) {
    const square = token.match(/^(\d+)[x×](\d+)$/);
    const keyed = token.match(/^(kernel|k|stride|s|padding|pad|p|heads|h|groups|g)(\d+(?:\.\d+)?)$/);
    if (WORDS[token]) {
      close();
      current = { word: WORDS[token], used: 0, params: {} };
    } else if (token === "output" || token === "classify" || token === "input" || token === "then") {
      close();
    } else if (token === "rebuild" || token === "reconstruct") {
      close();
      goal = "rebuild";
    } else if (current && square) {
      current.params[current.word.type.endsWith("Pool2d") ? "size" : "kernel"] = Number(square[1]);
    } else if (current && keyed) {
      const key = { k: "kernel", kernel: "kernel", s: "stride", stride: "stride", p: "padding", pad: "padding", padding: "padding", h: "heads", heads: "heads", g: "groups", groups: "groups" }[keyed[1]]!;
      current.params[key] = Number(keyed[2]);
    } else if (current && /^\d*\.?\d+%?$/.test(token)) {
      const key = current.word.numbers[current.used++];
      const value = token.endsWith("%") ? Number(token.slice(0, -1)) / 100 : Number(token);
      if (key) current.params[key] = value;
      else unknown.push(token);
    } else unknown.push(token);
  }
  close();
  return { layers, unknown, goal };
}

/** Wire a list of layers between an Input and an Output and repair the shapes. */
export function buildChain(
  layers: Array<{ type: LayerType; params?: Params }>,
  options: { name: string; data: DataConfig; goal?: string; training?: Partial<Project["training"]> },
): Project {
  const nodes: NetNode[] = [
    makeNode("Input", undefined, "input"),
    ...layers.map((l, i) => makeNode(l.type, l.params, `${LAYERS[l.type].stem}-${i + 1}`)),
    makeNode("Output", { goal: options.goal ?? "classify" }, "output"),
  ];
  return autoFix(
    layout({
      version: 2,
      name: options.name,
      data: options.data,
      training: { optimizer: "adam", lr: 0.002, batchSize: 32, epochs: 8, ...options.training },
      nodes,
      edges: nodes.slice(1).map((n, i) => makeEdge(nodes[i].id, n.id)),
      autoLayout: true,
    }),
  );
}

/** Shrinks the picture until each cell covers about 8 pixels, then asks every cell what it sees. */
const DETECTOR = "convblock 16 3 2 > convblock 32 3 2 > csp 32 1 > convblock 64 3 2 > csp 64 1 > sppf > convblock 64";

/** A small network that fits this data, for when the current one cannot be adapted. */
export function starterFor(p: Project): Project {
  const { input, task } = resolveData(p.data);
  const text = task === "detect" ? DETECTOR : task === "write" ? "embedding 96 > position > gpt 2 4 256 > layernorm" : input.tokens ? "embedding 32 > gru 32 > dense 32 > relu" : input.shape.length === 3 ? "conv 16 > relu > pool > conv 32 > relu > pool > dense 64 > relu" : input.shape.length === 2 ? "gru 32 > dense 32 > relu" : "dense 32 > relu > dense 32 > relu";
  return buildChain(parseRecipe(text).layers, { name: p.name, data: p.data, training: p.training });
}

/** Write a straight-line network back as a recipe. null when it branches or has settings no word covers. */
export function toRecipe(p: Project): string | null {
  const a = analyze(p);
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  const used = a.order.filter((id) => a.info.get(id)!.used).map((id) => byId.get(id)!);
  if (used.some((n) => sourcesOf(p, n.id).length > 1 || LAYERS[n.type].multi)) return null;
  const name = (n: NetNode) => {
    if (n.params.output === "all") return undefined; // no word says that every step is passed on
    if (n.type === "LSTM" && n.params.bidirectional) return "bilstm";
    if (n.type === "GRU" && n.params.bidirectional) return "bigru";
    // Several words can share a layer; pick the one whose presets match.
    const names = Object.keys(WORDS).filter((w) => WORDS[w].type === n.type);
    // These settings are written out below, not by the word itself.
    const spelled = n.type === "Conv2d" || n.type === "Conv1d" || n.type.endsWith("Pool2d") ? ["stride", "padding", "groups"] : ["bidirectional"];
    const fits = (w: string) => Object.entries({ ...LAYERS[n.type].defaults, ...WORDS[w].preset }).every(([k, v]) => WORDS[w].numbers.includes(k) || spelled.includes(k) || n.params[k] === v);
    return names.find(fits);
  };
  const layers = used.filter((n) => n.type !== "Input" && n.type !== "Output");
  if (layers.some((n) => !name(n))) return null;
  const words = layers.map((n) => {
    const w = name(n)!;
    if (n.type.endsWith("Pool2d")) return `${w} ${n.params.size}${n.params.stride === n.params.size ? "" : ` s${n.params.stride}`}`;
    if (n.type === "Conv2d" || n.type === "Conv1d") {
      const pad = n.params.padding === Math.floor(Number(n.params.kernel) / 2) ? "" : ` pad${n.params.padding}`;
      return `${w} ${n.params.filters} ${n.params.kernel}x${n.params.kernel}${n.params.stride === 1 ? "" : ` s${n.params.stride}`}${pad}${(n.params.groups ?? 1) === 1 ? "" : ` g${n.params.groups}`}`;
    }
    return [w, ...WORDS[w].numbers.map((k) => n.params[k])].join(" ");
  });
  const goal = p.nodes.find((n) => n.type === "Output")?.params.goal;
  return [...words, ...(goal === "rebuild" ? ["rebuild"] : [])].join(" > ");
}
