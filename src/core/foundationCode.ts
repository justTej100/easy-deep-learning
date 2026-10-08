/** Python for the blocks in foundation.ts. */
export const FOUNDATION_TORCH: Record<string, string> = {
  seriespatches: `
class SeriesPatches(nn.Module):
    """Even out every series, cut it into pieces and turn each piece into a vector."""

    def __init__(self, size, width, inner, scale, act="silu"):
        super().__init__()
        self.size, self.scale = size, scale
        self.short = nn.Linear(size, width)
        self.bend = nn.Sequential(nn.Linear(size, inner), nn.SiLU() if act == "silu" else nn.ReLU(), nn.Linear(inner, width)) if inner else None

    def forward(self, x):
        x = x.transpose(1, 2).unflatten(2, (-1, self.size))  # batch, series, pieces, readings
        if self.scale == "past":  # every piece is measured against itself and the ones before it
            count = self.size * torch.arange(1, x.shape[2] + 1, device=x.device)[:, None]
            middle = x.sum(dim=-1, keepdim=True).cumsum(dim=2) / count
            spread = x.square().sum(dim=-1, keepdim=True).cumsum(dim=2) / count - middle.square()
        else:
            middle = x.mean(dim=(2, 3), keepdim=True)
            spread = (x - middle).square().mean(dim=(2, 3), keepdim=True)
        x = (x - middle) / spread.clamp(min=1e-5).sqrt()
        if self.scale == "arcsinh":  # acts like a logarithm on large values
            x = torch.asinh(x)
        x = x.flatten(1, 2)  # one series after the other
        return self.short(x) + self.bend(x) if self.bend else self.short(x)`,
  timesblock: `
class TimesBlock(nn.Module):
    """One TimesFM 2.5 layer: attention to the past and a dense part, with norms before and after."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads, size = heads, width // heads
        self.norm = nn.ModuleList(nn.RMSNorm(width, eps=1e-6) for _ in range(4))
        self.level = nn.ModuleList(nn.RMSNorm(size, eps=1e-6) for _ in range(2))
        self.scale = nn.Parameter(torch.zeros(size))  # one learned scale per number in a question
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.dense = nn.Sequential(nn.Linear(width, inner, bias=False), nn.SiLU(), nn.Linear(inner, width, bias=False))

    def look(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        turn = angles(torch.arange(x.shape[1], device=x.device), q.shape[-1])
        q, k = self.level[0](spin(q, turn)), self.level[1](spin(k, turn))
        q = q * nn.functional.softplus(self.scale) / 0.6931  # starts at 1
        x = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(x.transpose(1, 2).flatten(2))

    def forward(self, x):
        x = x + self.norm[1](self.look(self.norm[0](x)))
        return x + self.norm[3](self.dense(self.norm[2](x)))`,
  groupseries: `
class SeriesLook(nn.Module):
    """Attention over the second-to-last axis, with a norm first. Positions are optional."""

    def __init__(self, width, heads, ordered):
        super().__init__()
        self.heads, self.ordered = heads, ordered
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(-2, -3) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        if self.ordered:
            turn = angles(torch.arange(x.shape[-2], device=x.device), q.shape[-1])
            q, k = spin(q, turn), spin(k, turn)
        found = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out(found.transpose(-2, -3).flatten(-2))


class GroupSeriesBlock(nn.Module):
    """One Chronos-2 layer: look along each series, then across the series, then a dense part."""

    def __init__(self, width, heads, series, inner):
        super().__init__()
        self.series = series
        self.time, self.group = SeriesLook(width, heads, ordered=True), SeriesLook(width, heads, ordered=False)
        self.dense = nn.Sequential(nn.RMSNorm(width, eps=1e-6), nn.Linear(width, inner, bias=False), nn.ReLU(), nn.Linear(inner, width, bias=False))

    def forward(self, x):
        x = x.unflatten(1, (self.series, -1))  # batch, series, pieces, features
        x = x + self.time(x)
        x = x + self.group(x.transpose(1, 2)).transpose(1, 2)  # the same moment in every series
        return (x + self.dense(x)).flatten(1, 2)`,
  adaptivemixer: `
class GatedMix(nn.Module):
    """A small dense part whose results are weighed by how much each one matters."""

    def __init__(self, size):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(size, 2 * size), nn.GELU(), nn.Linear(2 * size, size))
        self.weigh = nn.Linear(size, size)

    def forward(self, x):
        x = self.mix(x)
        return x * self.weigh(x).softmax(dim=-1)


class AdaptivePatchMixer(nn.Module):
    """Tiny Time Mixer layers that work on finer pieces and glue them back together."""

    def __init__(self, steps, width, pieces, layers):
        super().__init__()
        self.fine = (steps * pieces, width // pieces)
        self.norm = nn.ModuleList(nn.LayerNorm(self.fine[1]) for _ in range(2 * layers))
        self.time = nn.ModuleList(GatedMix(self.fine[0]) for _ in range(layers))
        self.features = nn.ModuleList(GatedMix(self.fine[1]) for _ in range(layers))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, *self.fine)
        for i, (time, features) in enumerate(zip(self.time, self.features)):
            x = x + time(self.norm[2 * i](x).transpose(1, 2)).transpose(1, 2)
            x = x + features(self.norm[2 * i + 1](x))
        return x.reshape(shape)`,
};

export const FOUNDATION_KERAS: Record<string, string> = {
  seriespatches: `
def series_patches(size, width, inner, scale, act="silu"):
    """Even out every series, cut it into pieces and turn each piece into a vector."""

    def apply(x):
        steps, series = x.shape[1:]
        pieces = steps // size
        x = ops.reshape(ops.transpose(x, (0, 2, 1)), (-1, series, pieces, size))
        if scale == "past":  # every piece is measured against itself and the ones before it
            count = (size * np.arange(1, pieces + 1)[:, None]).astype("float32")
            middle = ops.cumsum(ops.sum(x, axis=-1, keepdims=True), axis=2) / count
            spread = ops.cumsum(ops.sum(ops.square(x), axis=-1, keepdims=True), axis=2) / count - ops.square(middle)
        else:
            middle = ops.mean(x, axis=(2, 3), keepdims=True)
            spread = ops.mean(ops.square(x - middle), axis=(2, 3), keepdims=True)
        x = (x - middle) / ops.sqrt(ops.maximum(spread, 1e-5))
        if scale == "arcsinh":  # acts like a logarithm on large values
            x = ops.arcsinh(x)
        x = ops.reshape(x, (-1, series * pieces, size))  # one series after the other
        short = layers.Dense(width)(x)
        return short + layers.Dense(width)(layers.Dense(inner, activation=act)(x)) if inner else short

    return apply`,
  timesblock: `
@keras.saving.register_keras_serializable()
class QuestionScale(layers.Layer):
    """One learned scale per number in a question. All of them start at 1."""

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer="zeros")

    def call(self, x):
        return x * ops.softplus(self.scale) / 0.6931


def times_block(width, heads, inner):
    """One TimesFM 2.5 layer: attention to the past and a dense part, with norms before and after."""
    size = width // heads

    def norm(x):
        return layers.RMSNormalization(epsilon=1e-6)(x)

    def look(x):
        steps = x.shape[1]
        parts = ops.split(layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1)
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in parts)
        turn = angles(np.arange(steps), size)
        q, k = QuestionScale()(norm(spin(q, turn))), norm(spin(k, turn))
        later = np.triu(np.full((steps, steps), -1e9, dtype="float32"), 1)
        share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 + later, axis=-1)
        found = ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, steps, width))
        return layers.Dense(width, use_bias=False)(found)

    def apply(x):
        x = x + norm(look(norm(x)))
        y = layers.Dense(inner, activation="silu", use_bias=False)(norm(x))
        return x + norm(layers.Dense(width, use_bias=False)(y))

    return apply`,
  groupseries: `
def series_look(x, heads, ordered):
    """Attention over the middle axis, with a norm first. Positions are optional."""
    steps, width = x.shape[1:]
    size = width // heads
    x = layers.Dense(3 * width, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x))
    q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in ops.split(x, 3, axis=-1))
    if ordered:
        turn = angles(np.arange(steps), size)
        q, k = spin(q, turn), spin(k, turn)
    share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5, axis=-1)
    found = ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, steps, width))
    return layers.Dense(width, use_bias=False)(found)


def group_series_block(width, heads, series, inner):
    """One Chronos-2 layer: look along each series, then across the series, then a dense part."""

    def swap(x, rows, columns):
        x = ops.transpose(ops.reshape(x, (-1, rows, columns, width)), (0, 2, 1, 3))
        return ops.reshape(x, (-1, rows, width))

    def apply(x):
        steps = x.shape[1]
        pieces = steps // series
        x = ops.reshape(x, (-1, pieces, width))  # every series on its own
        x = x + series_look(x, heads, ordered=True)
        x = swap(x, series, pieces)  # the same moment in every series
        x = x + series_look(x, heads, ordered=False)
        x = ops.reshape(swap(x, pieces, series), (-1, steps, width))
        y = layers.Dense(inner, activation="relu", use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x))
        return x + layers.Dense(width, use_bias=False)(y)

    return apply`,
  adaptivemixer: `
def gated_mix(x):
    """A small dense part whose results are weighed by how much each one matters."""
    size = x.shape[-1]
    x = layers.Dense(size)(ops.gelu(layers.Dense(2 * size)(x), approximate=False))
    return x * layers.Dense(size, activation="softmax")(x)


def adaptive_patch_mixer(steps, width, pieces, depth):
    """Tiny Time Mixer layers that work on finer pieces and glue them back together."""

    def apply(x):
        x = ops.reshape(x, (-1, steps * pieces, width // pieces))
        for _ in range(depth):
            y = ops.transpose(layers.LayerNormalization(epsilon=1e-5)(x), (0, 2, 1))
            x = x + ops.transpose(gated_mix(y), (0, 2, 1))
            x = x + gated_mix(layers.LayerNormalization(epsilon=1e-5)(x))
        return ops.reshape(x, (-1, steps, width))

    return apply`,
};
