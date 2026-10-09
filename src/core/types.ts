export type LayerType =
  | "Input"
  | "Conv2d"
  | "Conv1d"
  | "ConvBlock"
  | "DepthwiseConv"
  | "CSPBlock"
  | "PyramidPool"
  | "Upsample"
  | "PatchEmbed"
  | "MaxPool2d"
  | "AvgPool2d"
  | "GlobalAvgPool"
  | "GlobalMaxPool"
  | "Flatten"
  | "Reshape"
  | "Linear"
  | "Embedding"
  | "PositionalEncoding"
  | "LSTM"
  | "GRU"
  | "MultiheadAttention"
  | "TransformerEncoder"
  | "TransformerDecoder"
  | "ResidualBlock"
  | "InvertedResidual"
  | "SqueezeExcite"
  | "Inception"
  | "DenseBlock"
  | "ConvNeXtBlock"
  | "PatchMerge"
  | "SwinBlock"
  | "FireModule"
  | "XceptionBlock"
  | "ShuffleUnit"
  | "ConvMixerBlock"
  | "PoolFormerBlock"
  | "AttentionCSP"
  | "CBAM"
  | "GhostUnit"
  | "RepVGGBlock"
  | "FocalBlock"
  | "NAFBlock"
  | "StarBlock"
  | "PixelShuffle"
  | "TemporalBlock"
  | "StateSpace"
  | "Hyena"
  | "ShortConv"
  | "RotaryLatentAttention"
  | "NativeSparseAttention"
  | "DeepNormStack"
  | "Res2NetBlock"
  | "SelectiveKernel"
  | "ECABlock"
  | "CoordBlock"
  | "RepLKBlock"
  | "LargeKernelAttention"
  | "InceptionNeXtBlock"
  | "UniversalBottleneck"
  | "NonLocal"
  | "SegFormerStage"
  | "TalkingHeads"
  | "ClassAttention"
  | "MobileViTBlock"
  | "AttentionGate"
  | "Codebook"
  | "ResidualGroup"
  | "RestormerBlock"
  | "LatentReader"
  | "AlibiAttention"
  | "SparseAttention"
  | "PerformerAttention"
  | "LinformerAttention"
  | "PrimerAttention"
  | "SquaredFeedForward"
  | "SphereAttention"
  | "SphereFeedForward"
  | "SharedEncoder"
  | "AttentionFree"
  | "MinimalRNN"
  | "LinearRecurrent"
  | "QuasiRNN"
  | "RWKV4Block"
  | "HungryHippo"
  | "AttentionPooling"
  | "ProductMemory"
  | "Maxout"
  | "SineDense"
  | "CapsuleRouting"
  | "NormFreeStage"
  | "HighResolution"
  | "UniRepLKBlock"
  | "SeparableUnit"
  | "MobileOneBlock"
  | "PartialConvBlock"
  | "RepViTBlock"
  | "AtrousPyramid"
  | "NestedUBlock"
  | "StripAttention"
  | "CrossStageBlock"
  | "DecoupledHead"
  | "ELANBlock"
  | "TwoWayDown"
  | "GELANBlock"
  | "InvertedCSP"
  | "SeparateDown"
  | "GaussianSample"
  | "FiniteScalar"
  | "MaskedEncoder"
  | "LongSkipTransformer"
  | "DiffusionBlock"
  | "PVTStage"
  | "CvTStage"
  | "CSWinStage"
  | "DaViTStage"
  | "BoTBlock"
  | "ConvTokenizer"
  | "SequencePool"
  | "MultiScaleLinearBlock"
  | "UniFormerBlock"
  | "InvolutionLayer"
  | "RedNetBlock"
  | "SplitAttentionBlock"
  | "OmniBlock"
  | "DeformableBlock"
  | "ResMLPBlock"
  | "GlobalFilterBlock"
  | "SpatialShiftBlock"
  | "RecursiveGateBlock"
  | "ConformerBlock"
  | "EBranchformerBlock"
  | "WhisperEncoder"
  | "SpeakerBlock"
  | "StatisticsPooling"
  | "HeadwiseLSTM"
  | "AttentiveSRU"
  | "OscillatorBank"
  | "ClosedFormRNN"
  | "DisentangledEncoder"
  | "FunnelBlock"
  | "NystromAttention"
  | "ModernBertLayer"
  | "PalmBlock"
  | "CappedAttention"
  | "SwitchExperts"
  | "DepthRouter"
  | "ChunkedAttention"
  | "SharedKeyAttention"
  | "SigmoidExperts"
  | "PerLayerInput"
  | "TransformerXLBlock"
  | "InfiniAttention"
  | "TestTimeLinear"
  | "MemoryHops"
  | "S5Block"
  | "MegaBlock"
  | "FlooredMemory"
  | "FinchBlock"
  | "FeatureCross"
  | "FeatureTokens"
  | "FeatureTransformer"
  | "SharedEnsemble"
  | "WaveFeatures"
  | "ScaledDense"
  | "PatchSeries"
  | "SignalAttention"
  | "SeriesMixer"
  | "ResidualForecast"
  | "SplitLinear"
  | "DuelingHead"
  | "ImpalaStage"
  | "SoftSlotExperts"
  | "RunningNorm"
  | "SimbaBlock"
  | "UnitSphereStart"
  | "SimbaV2Block"
  | "GatedTransformerXL"
  | "TrajectoryTransformer"
  | "LatentDense"
  | "ImaginedSteps"
  | "TokenLearner"
  | "FilmConv1d"
  | "UpConv1d"
  | "ActionQueries"
  | "SpaceTimeTransformer"
  | "FramePredictor"
  | "VideoRotary"
  | "TwoExperts"
  | "LookThenPlan"
  | "SeriesPatches"
  | "TimesBlock"
  | "GroupSeriesBlock"
  | "AdaptivePatchMixer"
  | "Captions"
  | "Canon"
  | "Mamba3"
  | "Engram"
  | "CompressedAttention"
  | "HyperStreams"
  | "LoopedTransformer"
  | "RecursiveReasoner"
  | "PictureTransformer"
  | "Unpatchify"
  | "MambaVisionMixer"
  | "AreaAttention"
  | "Match"
  | "LastStep"
  | "Highway"
  | "KAN"
  | "FourierMix"
  | "GatedMLP"
  | "WaveNetBlock"
  | "Retention"
  | "DiffAttention"
  | "GriffinBlock"
  | "MatrixLSTM"
  | "UpConv"
  | "LocalNorm"
  | "Noise"
  | "MixerBlock"
  | "GroupedAttention"
  | "Mamba"
  | "Mamba2"
  | "RWKVTime"
  | "RWKVChannel"
  | "LearnedPosition"
  | "RMSNorm"
  | "CausalAttention"
  | "LinearAttention"
  | "DeltaNet"
  | "GatedDeltaNet"
  | "KimiDelta"
  | "LatentAttention"
  | "FeedForward"
  | "MixtureOfExperts"
  | "AttentionResidual"
  | "ReLU"
  | "LeakyReLU"
  | "GELU"
  | "SiLU"
  | "SiTU"
  | "Sigmoid"
  | "Tanh"
  | "Softmax"
  | "Dropout"
  | "BatchNorm"
  | "LayerNorm"
  | "Add"
  | "Concat"
  | "LoopBlock"
  | "Output";

/**
 * What flows along a wire, without the batch dimension.
 *   [C, H, W] image / feature maps    [L, F] sequence    [F] vector
 * `tokens` marks integer ids of shape [L]; only an Embedding can read those.
 */
export type Tensor = {
  shape: number[];
  tokens?: boolean;
  /** How many different ids there are, when the dataset does not decide it. */
  vocab?: number;
  /** One for every class instead of one for every example: it comes from the captions. */
  captions?: boolean;
  /** Already one score per class. */
  scores?: boolean;
};

export type ParamValue = number | string | boolean;
export type Params = Record<string, ParamValue>;

export type NetNode = {
  id: string;
  type: LayerType;
  params: Params;
  x: number;
  y: number;
};

export type NetEdge = { id: string; source: string; target: string };

export type DatasetId =
  | "digits"
  | "fashion"
  | "cifar10"
  | "spiral"
  | "circles"
  | "waves"
  | "reviews"
  | "csv"
  | "images"
  | "shapes"
  | "boxes"
  | "text";

/** What the network is asked for. The dataset decides. */
export type Task = "classify" | "detect" | "write";

export type DataConfig = {
  id: DatasetId;
  /** "images" and "boxes" (your own folders). `size` is also the reading window of "text". */
  channels?: number;
  size?: number;
  /** Only used by "csv": numeric feature columns and the label column. */
  columns?: string[];
  labelColumn?: string;
  /** "images", "boxes" and "csv" */
  classNames?: string[];
};

export type OptimizerId = "adam" | "sgd" | "rmsprop";

export type TrainConfig = {
  optimizer: OptimizerId;
  lr: number;
  batchSize: number;
  epochs: number;
};

export type Project = {
  version: 2;
  name: string;
  data: DataConfig;
  training: TrainConfig;
  nodes: NetNode[];
  edges: NetEdge[];
  /** Keep the canvas tidy automatically until the user drags something. */
  autoLayout: boolean;
};
