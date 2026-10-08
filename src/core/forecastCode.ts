/** Python for the blocks in forecast.ts. */
export const FORECAST_TORCH: Record<string, string> = {
  patch_series: `
class PatchSeriesLayer(nn.Module):
    """Attention, then a small dense network, each with a shortcut and a batch norm after it."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.2, batch_first=True)
        self.dense = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Dropout(0.2), nn.Linear(inner, width))
        self.norm1, self.norm2, self.drop = nn.BatchNorm1d(width), nn.BatchNorm1d(width), nn.Dropout(0.2)

    def forward(self, x):
        x = x + self.drop(self.attention(x, x, x, need_weights=False)[0])
        x = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.dense(x))
        return self.norm2(x.transpose(1, 2)).transpose(1, 2)


class PatchSeries(nn.Module):
    """Cut each signal into pieces and let the pieces look at each other (PatchTST)."""

    def __init__(self, steps, size, stride, width, heads, layers, inner):
        super().__init__()
        starts = torch.arange((steps - size) // stride + 2) * stride
        # Places past the end read the last value again.
        self.register_buffer("places", (starts[:, None] + torch.arange(size)).clamp(max=steps - 1))
        self.embed, self.drop = nn.Linear(size, width), nn.Dropout(0.2)
        self.position = nn.Parameter(torch.rand(len(starts), width) * 0.04 - 0.02)
        self.layers = nn.Sequential(*(PatchSeriesLayer(width, heads, inner) for _ in range(layers)))

    def forward(self, x):
        batch, _, signals = x.shape
        x = (x - x.mean(dim=1, keepdim=True)) / (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        x = x.transpose(1, 2).flatten(0, 1)[:, self.places]  # every signal on its own, in pieces
        x = self.layers(self.drop(self.embed(x) + self.position))
        return x.unflatten(0, (batch, signals)).transpose(1, 2).flatten(2)`,
  signal_attention: `
class SignalAttention(nn.Module):
    """Make one vector of each whole signal and let the signals look at each other (iTransformer)."""

    def __init__(self, steps, width, heads, layers, inner):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(steps, width), nn.Dropout(0.1))
        self.layers = nn.Sequential(
            *(nn.TransformerEncoderLayer(width, heads, inner, dropout=0.1, activation="gelu", batch_first=True) for _ in range(layers))
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        x = (x - x.mean(dim=1, keepdim=True)) / (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        return self.norm(self.layers(self.embed(x.transpose(1, 2))))`,
  series_mixer: `
class SeriesMixer(nn.Module):
    """A dense layer across time, then a small dense network across features (TSMixer)."""

    def __init__(self, steps, width, inner):
        super().__init__()
        # One norm for every step of every feature.
        self.norm1, self.norm2 = nn.BatchNorm1d(steps * width), nn.BatchNorm1d(steps * width)
        self.time, self.drop = nn.Linear(steps, steps), nn.Dropout(0.1)
        self.features = nn.Sequential(nn.Linear(width, inner), nn.ReLU(), nn.Dropout(0.1), nn.Linear(inner, width))

    def forward(self, x):
        y = self.norm1(x.flatten(1)).view_as(x)
        x = x + self.drop(self.time(y.transpose(1, 2)).relu().transpose(1, 2))
        y = self.norm2(x.flatten(1)).view_as(x)
        return x + self.drop(self.features(y))`,
  residual_forecast: `
class ResidualForecast(nn.Module):
    """Each block subtracts what it can explain and adds its part to the forecast (N-BEATS)."""

    def __init__(self, steps, units, blocks, horizon):
        super().__init__()
        self.sizes = [steps, horizon]
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(steps, units), nn.ReLU(),
                nn.Linear(units, units), nn.ReLU(),
                nn.Linear(units, units), nn.ReLU(),
                nn.Linear(units, units), nn.ReLU(),
                nn.Linear(units, steps + horizon),
            )
            for _ in range(blocks)
        )

    def forward(self, x):
        forecast = 0
        for block in self.blocks:
            explained, part = block(x).split(self.sizes, dim=-1)
            x, forecast = x - explained, forecast + part
        return forecast`,
  split_linear: `
class SplitLinear(nn.Module):
    """One dense layer across time for the trend and one for the rest (DLinear)."""

    def __init__(self, steps, horizon, window):
        super().__init__()
        self.window = window
        self.trend, self.rest = nn.Linear(steps, horizon), nn.Linear(steps, horizon)

    def forward(self, x):
        x = x.transpose(1, 2)
        ends = ((self.window - 1) // 2, self.window // 2)  # repeat the first and last value, to keep the length
        trend = nn.functional.avg_pool1d(nn.functional.pad(x, ends, mode="replicate"), self.window, stride=1)
        return (self.trend(trend) + self.rest(x - trend)).transpose(1, 2)`,
};

export const FORECAST_KERAS: Record<string, string> = {
  patch_series: `
@keras.saving.register_keras_serializable()
class SeriesPieces(layers.Layer):
    """Even out every signal and cut it into overlapping pieces, each signal on its own."""

    def __init__(self, size, stride, **kwargs):
        super().__init__(**kwargs)
        self.size, self.stride = size, stride

    def call(self, x):
        steps = x.shape[1]
        starts = np.arange((steps - self.size) // self.stride + 2) * self.stride
        places = np.minimum(starts[:, None] + np.arange(self.size), steps - 1)  # past the end, read the last value again
        x = (x - ops.mean(x, axis=1, keepdims=True)) / ops.sqrt(ops.var(x, axis=1, keepdims=True) + 1e-5)
        x = ops.reshape(ops.transpose(x, (0, 2, 1)), (-1, steps))
        return ops.reshape(ops.take(x, places.reshape(-1).astype("int32"), axis=1), (-1, len(starts), self.size))

    def get_config(self):
        return {**super().get_config(), "size": self.size, "stride": self.stride}


@keras.saving.register_keras_serializable()
class PiecePosition(layers.Layer):
    """Add a learned vector for each place."""

    def build(self, shape):
        self.place = self.add_weight(shape=tuple(shape[1:]), initializer=keras.initializers.RandomUniform(-0.02, 0.02))

    def call(self, x):
        return x + self.place


def patch_series(steps, size, stride, width, heads, rounds, inner):
    """Cut each signal into pieces and let the pieces look at each other (PatchTST)."""

    def apply(x):
        signals = x.shape[-1]
        x = PiecePosition()(layers.Dense(width)(SeriesPieces(size, stride)(x)))
        pieces = x.shape[1]
        x = layers.Dropout(0.2)(x)
        for _ in range(rounds):
            y = layers.MultiHeadAttention(heads, key_dim=width // heads, dropout=0.2)(x, x)
            x = layers.BatchNormalization()(x + layers.Dropout(0.2)(y))
            y = layers.Dropout(0.2)(layers.Dense(inner, activation="gelu")(x))
            x = layers.BatchNormalization()(x + layers.Dropout(0.2)(layers.Dense(width)(y)))
        x = ops.transpose(ops.reshape(x, (-1, signals, pieces, width)), (0, 2, 1, 3))
        return ops.reshape(x, (-1, pieces, signals * width))

    return apply`,
  signal_attention: `
def signal_attention(steps, width, heads, rounds, inner):
    """Make one vector of each whole signal and let the signals look at each other (iTransformer)."""

    def apply(x):
        x = (x - ops.mean(x, axis=1, keepdims=True)) / ops.sqrt(ops.var(x, axis=1, keepdims=True) + 1e-5)
        x = layers.Dropout(0.1)(layers.Dense(width)(ops.transpose(x, (0, 2, 1))))
        for _ in range(rounds):
            y = layers.MultiHeadAttention(heads, key_dim=width // heads, dropout=0.1)(x, x)
            x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dropout(0.1)(y))
            y = layers.Dropout(0.1)(layers.Dense(inner, activation="gelu")(x))
            x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dropout(0.1)(layers.Dense(width)(y)))
        return layers.LayerNormalization(epsilon=1e-5)(x)

    return apply`,
  series_mixer: `
def series_mixer(steps, width, inner):
    """A dense layer across time, then a small dense network across features (TSMixer)."""

    def norm(x):  # one norm for every step of every feature
        return layers.Reshape((steps, width))(layers.BatchNormalization()(layers.Reshape((steps * width,))(x)))

    def apply(x):
        y = layers.Dense(steps, activation="relu")(ops.transpose(norm(x), (0, 2, 1)))
        x = x + layers.Dropout(0.1)(ops.transpose(y, (0, 2, 1)))
        y = layers.Dropout(0.1)(layers.Dense(inner, activation="relu")(norm(x)))
        return x + layers.Dropout(0.1)(layers.Dense(width)(y))

    return apply`,
  residual_forecast: `
def residual_forecast(steps, units, blocks, horizon):
    """Each block subtracts what it can explain and adds its part to the forecast (N-BEATS)."""

    def apply(x):
        forecast = 0
        for _ in range(blocks):
            y = x
            for _ in range(4):
                y = layers.Dense(units, activation="relu")(y)
            y = layers.Dense(steps + horizon)(y)
            x, forecast = x - y[:, :steps], forecast + y[:, steps:]
        return forecast

    return apply`,
  split_linear: `
def split_linear(steps, horizon, window):
    """One dense layer across time for the trend and one for the rest (DLinear)."""

    def apply(x):
        # Repeat the first and last value, to keep the length.
        ends = [ops.repeat(x[:, :1], (window - 1) // 2, axis=1), x, ops.repeat(x[:, -1:], window // 2, axis=1)]
        trend = layers.AveragePooling1D(window, strides=1)(ops.concatenate(ends, axis=1))
        smooth, rest = (ops.transpose(part, (0, 2, 1)) for part in (trend, x - trend))
        return ops.transpose(layers.Dense(horizon)(smooth) + layers.Dense(horizon)(rest), (0, 2, 1))

    return apply`,
};
