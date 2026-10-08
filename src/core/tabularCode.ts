/** Python for the blocks in tabular.ts. */
export const TABULAR_TORCH: Record<string, string> = {
  feature_cross: `
class FeatureCross(nn.Module):
    """Multiply the input by a mix of what came out so far: the cross network of DCN-V2."""

    def __init__(self, width, layers, rank):
        super().__init__()
        mix = lambda: nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width)) if rank else nn.Linear(width, width)
        self.mixes = nn.ModuleList([mix() for _ in range(layers)])

    def forward(self, x):
        start = x
        for mix in self.mixes:
            x = start * mix(x) + x
        return x`,
  feature_tokens: `
class FeatureTokens(nn.Module):
    """A vector for every number, plus one at the end that will collect the answer."""

    def __init__(self, features, size):
        super().__init__()
        start = lambda count: nn.Parameter(torch.empty(count, size).uniform_(-(size**-0.5), size**-0.5))
        self.scale, self.lean, self.answer = start(features), start(features), start(1)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.scale + self.lean
        return torch.cat([tokens, self.answer.expand(len(x), 1, -1)], dim=1)`,
  feature_transformer: `
class ColumnBlock(nn.Module):
    """Attention between all columns, then a dense part gated by ReLU (ReGLU)."""

    def __init__(self, width, heads, inner, first):
        super().__init__()
        self.before = nn.Identity() if first else nn.LayerNorm(width)  # the official code skips the very first norm
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.up, self.down = nn.Linear(width, 2 * inner), nn.Linear(inner, width)

    def forward(self, x):
        y = self.before(x)
        x = x + self.attention(y, y, y, need_weights=False)[0]
        value, gate = self.up(self.norm(x)).chunk(2, dim=-1)
        return x + self.down(value * torch.relu(gate))


class FeatureTransformer(nn.Sequential):
    """The blocks of FT-Transformer."""

    def __init__(self, width, heads, inner, layers):
        super().__init__(*[ColumnBlock(width, heads, inner, first=i == 0) for i in range(layers)])`,
  shared_ensemble: `
class SharedDense(nn.Module):
    """One dense layer for all copies. Each copy scales what goes in and what comes out."""

    def __init__(self, width, units, copies, first):
        super().__init__()
        reach = width**-0.5
        self.weight = nn.Parameter(torch.empty(width, units).uniform_(-reach, reach))
        # Random signs in the first layer make the copies differ from the start.
        self.before = nn.Parameter(torch.randint(0, 2, (copies, width)) * 2.0 - 1 if first else torch.ones(copies, width))
        self.after = nn.Parameter(torch.ones(copies, units))
        self.bias = nn.Parameter(torch.empty(units).uniform_(-reach, reach).repeat(copies, 1))

    def forward(self, x):
        return (x * self.before) @ self.weight * self.after + self.bias


class SharedEnsemble(nn.Module):
    """Many dense networks that share nearly all their weights, as in TabM."""

    def __init__(self, width, units, copies, layers):
        super().__init__()
        self.layers = nn.ModuleList([SharedDense(units if i else width, units, copies, first=i == 0) for i in range(layers)])

    def forward(self, x):
        x = x.unsqueeze(1)  # every copy reads the same row
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x`,
  wave_features: `
class WaveFeatures(nn.Module):
    """Every number, next to a few values read off from waves of its own (PBLD embeddings)."""

    def __init__(self, features, waves, size):
        super().__init__()
        self.speed = nn.Parameter(torch.randn(features, waves) * 0.1)
        self.shift = nn.Parameter((torch.rand(features, waves) * 2 - 1) * torch.pi)
        self.mix = nn.Parameter(torch.randn(features, waves, size - 1) * waves**-0.5)
        self.lean = nn.Parameter(torch.zeros(features, size - 1))

    def forward(self, x):
        x = x.unsqueeze(-1)
        wave = torch.cos(2 * torch.pi * x * self.speed + self.shift)
        return torch.cat([x, torch.einsum("bfw,fws->bfs", wave, self.mix) + self.lean], dim=-1).flatten(1)`,
  scaled_dense: `
class ScaledDense(nn.Module):
    """A dense layer whose sums are divided by the root of the input size, with a learned bend: the layer of RealMLP."""

    def __init__(self, width, units, bend, dial):
        super().__init__()
        self.bend = getattr(nn.functional, bend)
        self.dial = nn.Parameter(torch.ones(width)) if dial else 1.0
        self.weight = nn.Parameter(torch.randn(width, units))
        self.bias = nn.Parameter(torch.randn(units))
        self.amount = nn.Parameter(torch.ones(units))  # 0 leaves a neuron straight, 1 bends it fully

    def forward(self, x):
        x = (x * self.dial) @ self.weight / len(self.weight) ** 0.5 + self.bias
        return x + self.amount * (self.bend(x) - x)`,
};

export const TABULAR_KERAS: Record<string, string> = {
  feature_cross: `
def feature_cross(width, layers, rank):
    """Multiply the input by a mix of what came out so far: the cross network of DCN-V2."""
    dense, count = keras.layers.Dense, layers

    def apply(x):
        start = x
        for _ in range(count):
            mix = dense(width)(dense(rank, use_bias=False)(x) if rank else x)
            x = start * mix + x
        return x

    return apply`,
  feature_tokens: `
@keras.saving.register_keras_serializable()
class FeatureTokens(layers.Layer):
    """A vector for every number, plus one at the end that will collect the answer."""

    def __init__(self, features, size, **kwargs):
        super().__init__(**kwargs)
        self.features, self.size = features, size

    def build(self, shape):
        reach = self.size**-0.5
        start = lambda count: self.add_weight(shape=(count, self.size), initializer=keras.initializers.RandomUniform(-reach, reach))
        self.scale, self.lean, self.answer = start(self.features), start(self.features), start(1)

    def call(self, x):
        tokens = x[..., None] * self.scale + self.lean
        return ops.concatenate([tokens, ops.ones_like(tokens[:, :1]) * self.answer], axis=1)`,
  feature_transformer: `
def feature_transformer(width, heads, inner, layers):
    """The blocks of FT-Transformer: attention between all columns, then a dense part gated by ReLU."""
    part, count = keras.layers, layers

    def apply(x):
        for i in range(count):
            y = part.LayerNormalization(epsilon=1e-5)(x) if i else x  # the official code skips the very first norm
            x = x + part.MultiHeadAttention(heads, width // heads)(y, y)
            y = part.Dense(2 * inner)(part.LayerNormalization(epsilon=1e-5)(x))
            value, gate = ops.split(y, 2, axis=-1)
            x = x + part.Dense(width)(value * ops.relu(gate))
        return x

    return apply`,
  shared_ensemble: `
@keras.saving.register_keras_serializable()
class SharedDense(layers.Layer):
    """One dense layer for all copies. Each copy scales what goes in and what comes out."""

    def __init__(self, width, units, copies, first, **kwargs):
        super().__init__(**kwargs)
        self.width, self.units, self.copies, self.first = width, units, copies, first

    def build(self, shape):
        reach = self.width**-0.5
        start = keras.initializers.RandomUniform(-reach, reach)
        self.kernel = self.add_weight(shape=(self.width, self.units), initializer=start)
        self.before = self.add_weight(shape=(self.copies, self.width), initializer="ones")
        self.after = self.add_weight(shape=(self.copies, self.units), initializer="ones")
        self.bias = self.add_weight(shape=(self.copies, self.units), initializer="zeros")
        self.bias.assign(np.tile(np.random.uniform(-reach, reach, (1, self.units)), (self.copies, 1)).astype("float32"))
        if self.first:  # random signs make the copies differ from the start
            self.before.assign(np.random.choice([-1.0, 1.0], (self.copies, self.width)).astype("float32"))

    def call(self, x):
        return ops.matmul(x * self.before, self.kernel) * self.after + self.bias


def shared_ensemble(width, units, copies, layers):
    """Many dense networks that share nearly all their weights, as in TabM."""

    def apply(x):
        x = ops.expand_dims(x, 1)  # every copy reads the same row
        for i in range(layers):
            x = ops.relu(SharedDense(units if i else width, units, copies, first=i == 0)(x))
        return x

    return apply`,
  wave_features: `
@keras.saving.register_keras_serializable()
class WaveFeatures(layers.Layer):
    """Every number, next to a few values read off from waves of its own (PBLD embeddings)."""

    def __init__(self, features, waves, size, **kwargs):
        super().__init__(**kwargs)
        self.features, self.waves, self.size = features, waves, size

    def build(self, shape):
        random, f, w, s = keras.initializers, self.features, self.waves, self.size - 1
        self.speed = self.add_weight(shape=(f, w), initializer=random.RandomNormal(stddev=0.1))
        self.shift = self.add_weight(shape=(f, w), initializer=random.RandomUniform(-np.pi, np.pi))
        self.mix = self.add_weight(shape=(f, w, s), initializer=random.RandomNormal(stddev=w**-0.5))
        self.lean = self.add_weight(shape=(f, s), initializer="zeros")

    def call(self, x):
        x = x[..., None]
        wave = ops.cos(2 * np.pi * x * self.speed + self.shift)
        x = ops.concatenate([x, ops.einsum("bfw,fws->bfs", wave, self.mix) + self.lean], axis=-1)
        return ops.reshape(x, (-1, self.features * self.size))`,
  scaled_dense: `
@keras.saving.register_keras_serializable()
class ScaledDense(layers.Layer):
    """A dense layer whose sums are divided by the root of the input size, with a learned bend: the layer of RealMLP."""

    def __init__(self, width, units, bend, dial, **kwargs):
        super().__init__(**kwargs)
        self.width, self.units, self.bend, self.dial = width, units, bend, dial

    def build(self, shape):
        random = lambda *size: self.add_weight(shape=size, initializer=keras.initializers.RandomNormal(stddev=1.0))
        self.kernel, self.bias = random(self.width, self.units), random(self.units)
        self.amount = self.add_weight(shape=(self.units,), initializer="ones")  # 0 leaves a neuron straight, 1 bends it fully
        self.volume = self.add_weight(shape=(self.width,), initializer="ones") if self.dial else None

    def call(self, x):
        x = x * self.volume if self.dial else x
        x = ops.matmul(x, self.kernel) / self.width**0.5 + self.bias
        return x + self.amount * (keras.activations.get(self.bend)(x) - x)`,
};
