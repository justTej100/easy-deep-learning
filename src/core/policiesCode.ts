/** Python for the blocks in policies.ts. */
export const POLICIES_TORCH: Record<string, string> = {
  gtrxl: `
class StreamGate(nn.Module):
    """Decide like a GRU how much of the old stream to replace. It starts almost closed."""

    def __init__(self, width):
        super().__init__()
        self.new, self.old = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, 2 * width, bias=False)
        self.kept = nn.Linear(width, width, bias=False)
        self.stay = nn.Parameter(torch.full((width,), 2.0))

    def forward(self, x, y):
        (a, b, c), (d, e) = self.new(y).chunk(3, dim=-1), self.old(x).chunk(2, dim=-1)
        reset, share = torch.sigmoid(a + d), torch.sigmoid(b + e - self.stay)
        return (1 - share) * x + share * torch.tanh(c + self.kept(reset * x))


class GatedTransformerXL(nn.Module):
    """Causal attention that knows how far back each step is, with gates in place of skip connections, as in GTrXL."""

    def __init__(self, width, heads, size, inner, gate=True):
        super().__init__()
        self.heads, self.size = heads, size
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * heads * size, bias=False)
        self.place, self.out = nn.Linear(width, heads * size, bias=False), nn.Linear(heads * size, width, bias=False)
        self.any_key, self.any_place = nn.Parameter(torch.zeros(heads, size)), nn.Parameter(torch.zeros(heads, size))
        self.dense = nn.Sequential(nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width))
        self.gates = nn.ModuleList([StreamGate(width), StreamGate(width)]) if gate else None

    def look(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, self.size) for t in self.qkv(x).chunk(3, dim=-1))
        now = torch.arange(steps, device=x.device)
        back = now[:, None] - now  # how many steps ago
        angle = now[:, None] * 10000.0 ** (-torch.arange(0, width, 2, device=x.device) / width)
        waves = torch.cat([angle.sin(), angle.cos()], dim=-1)[:, :width]
        place = self.place(waves)[back.clamp(min=0)].view(steps, steps, self.heads, self.size)
        fit = torch.einsum("bihs,bjhs->bhij", q + self.any_key, k) + torch.einsum("bihs,ijhs->bhij", q + self.any_place, place)
        share = (fit / self.size**0.5).masked_fill(back < 0, float("-inf")).softmax(dim=-1)
        return self.out(torch.einsum("bhij,bjhs->bihs", share, v).flatten(2))

    def forward(self, x):
        join = self.gates or [torch.add, torch.add]
        x = join[0](x, torch.relu(self.look(self.norm1(x))))
        return join[1](x, torch.relu(self.dense(self.norm2(x))))`,
  trajectory: `
class TrajectoryTransformer(nn.Module):
    """Read goal, situation and move of every step as three words, as in the Decision Transformer."""

    def __init__(self, steps, features, width, actions, layers, heads):
        super().__init__()
        self.parts = [1, features - 1 - actions, actions]
        self.embed = nn.ModuleList([nn.Linear(size, width) for size in self.parts])
        self.time = nn.Parameter(torch.randn(steps, width) * 0.02)  # the three words of a step share one position
        self.first, self.last = nn.LayerNorm(width), nn.LayerNorm(width)
        self.look = nn.ModuleList([CausalAttention(width, heads) for _ in range(layers)])
        self.think = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)) for _ in range(layers)]
        )

    def forward(self, x):
        words = [embed(part) + self.time for embed, part in zip(self.embed, x.split(self.parts, dim=-1))]
        x = self.first(torch.stack(words, dim=2).flatten(1, 2))  # goal, situation, move, goal, ...
        for look, think in zip(self.look, self.think):
            x = x + look(x)
            x = x + think(x)
        return self.last(x)[:, 1::3]  # at each situation, before the move is known`,
  latent_dense: `
class LatentDense(nn.Module):
    """Dense, layer norm, then Mish or groups that add up to one (SimNorm), as in TD-MPC2."""

    def __init__(self, inputs, outputs, group=0):
        super().__init__()
        self.dense, self.norm, self.group = nn.Linear(inputs, outputs), nn.LayerNorm(outputs), group

    def forward(self, x):
        x = self.norm(self.dense(x))
        if not self.group:
            return nn.functional.mish(x)
        return x.unflatten(-1, (-1, self.group)).softmax(dim=-1).flatten(-2)`,
  imagined: `
class ImaginedSteps(nn.Module):
    """Pick a move, predict what follows, and go on from there: the world model of TD-MPC2."""

    def __init__(self, width, steps, inner, actions, group):
        super().__init__()
        self.steps = steps
        self.choose = nn.Sequential(LatentDense(width, inner), LatentDense(inner, inner), nn.Linear(inner, actions))
        self.predict = nn.Sequential(LatentDense(width + actions, inner), LatentDense(inner, inner), LatentDense(inner, width, group))

    def forward(self, x):
        for _ in range(self.steps):
            move = torch.tanh(self.choose(x))
            x = self.predict(torch.cat([x, move], dim=-1))
        return x`,
};

export const POLICIES_KERAS: Record<string, string> = {
  gtrxl: `
@keras.saving.register_keras_serializable()
class StartValue(layers.Layer):
    """Add one learned number per channel, all starting at the same value."""

    def __init__(self, start, **kwargs):
        super().__init__(**kwargs)
        self.start = start

    def build(self, shape):
        self.level = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(self.start))

    def call(self, x):
        return x + self.level

    def get_config(self):
        return {**super().get_config(), "start": self.start}


@keras.saving.register_keras_serializable()
class EpisodeAttention(layers.Layer):
    """Causal attention that knows how far back each step is, as in Transformer-XL."""

    def __init__(self, heads, size, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.size = heads, size

    def build(self, shape):
        steps, width, total = shape[1], shape[2], self.heads * self.size
        self.qkv = self.add_weight(shape=(width, 3 * total), initializer="glorot_uniform")
        self.place = self.add_weight(shape=(width, total), initializer="glorot_uniform")
        self.out = self.add_weight(shape=(total, width), initializer="glorot_uniform")
        self.any_key = self.add_weight(shape=(self.heads, self.size), initializer="zeros")
        self.any_place = self.add_weight(shape=(self.heads, self.size), initializer="zeros")
        now = np.arange(steps)
        back = now[:, None] - now  # how many steps ago
        angle = now[:, None] * 10000.0 ** (-np.arange(0, width, 2) / width)
        waves = np.concatenate([np.sin(angle), np.cos(angle)], axis=-1)[:, :width]
        self.waves = waves[np.maximum(back, 0)].astype("float32")
        self.later = (back < 0).astype("float32")

    def call(self, x):
        steps, heads, size = x.shape[1], self.heads, self.size
        q, k, v = (ops.reshape(t, (-1, steps, heads, size)) for t in ops.split(ops.matmul(x, self.qkv), 3, axis=-1))
        place = ops.reshape(ops.matmul(self.waves, self.place), (steps, steps, heads, size))
        fit = ops.einsum("bihs,bjhs->bhij", q + self.any_key, k) + ops.einsum("bihs,ijhs->bhij", q + self.any_place, place)
        share = ops.softmax(fit / size**0.5 - 1e9 * self.later)
        return ops.matmul(ops.reshape(ops.einsum("bhij,bjhs->bihs", share, v), (-1, steps, heads * size)), self.out)

    def get_config(self):
        return {**super().get_config(), "heads": self.heads, "size": self.size}


def gated_transformer_xl(width, heads, size, inner, gate=True):
    """Attention and a dense part, with gates in place of skip connections, as in GTrXL."""

    def dense(units):
        return layers.Dense(units, use_bias=False)

    def join(x, y):
        if not gate:
            return x + y
        (a, b, c), (d, e) = ops.split(dense(3 * width)(y), 3, axis=-1), ops.split(dense(2 * width)(x), 2, axis=-1)
        reset, share = ops.sigmoid(a + d), ops.sigmoid(StartValue(-2.0)(b + e))  # starts almost closed
        return (1 - share) * x + share * ops.tanh(c + dense(width)(reset * x))

    def apply(x):
        y = EpisodeAttention(heads, size)(layers.LayerNormalization(epsilon=1e-5)(x))
        x = join(x, ops.relu(y))
        y = layers.Dense(inner, activation="relu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return join(x, layers.Dense(width, activation="relu")(y))

    return apply`,
  trajectory: `
@keras.saving.register_keras_serializable()
class StepTime(layers.Layer):
    """Add a learned vector per step, shared by the goal, situation and move of that step."""

    def build(self, shape):
        self.time = self.add_weight(shape=(shape[1], 1, shape[3]), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return x + self.time


def trajectory_transformer(steps, features, width, actions, layers, heads):
    """Read goal, situation and move of every step as three words, as in the Decision Transformer."""
    dense = keras.layers.Dense

    def norm(x):
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    def apply(x):
        parts = [x[..., :1], x[..., 1 : features - actions], x[..., features - actions :]]
        words = StepTime()(ops.stack([dense(width)(part) for part in parts], axis=2))
        x = norm(ops.reshape(words, (-1, 3 * steps, width)))  # goal, situation, move, goal, ...
        for _ in range(layers):
            x = x + causal_attention(width, heads)(x)
            x = x + dense(width)(ops.gelu(dense(4 * width)(norm(x)), approximate=False))
        return ops.reshape(norm(x), (-1, steps, 3, width))[:, :, 1]  # at each situation, before the move is known

    return apply`,
  latent_dense: `
def latent_dense(inputs, outputs, group=0):
    """Dense, layer norm, then Mish or groups that add up to one (SimNorm), as in TD-MPC2."""

    def apply(x):
        x = layers.LayerNormalization(epsilon=1e-5)(layers.Dense(outputs)(x))
        if not group:
            return x * ops.tanh(ops.softplus(x))
        parts = ops.reshape(x, (-1, *x.shape[1:-1], outputs // group, group))
        return ops.reshape(ops.softmax(parts), (-1, *x.shape[1:]))

    return apply`,
  imagined: `
def imagined_steps(width, steps, inner, actions, group):
    """Pick a move, predict what follows, and go on from there: the world model of TD-MPC2."""

    def apply(x):
        start = keras.Input(x.shape[1:])
        y = latent_dense(inner, inner)(latent_dense(width, inner)(start))
        move = ops.tanh(layers.Dense(actions)(y))
        y = latent_dense(width + actions, inner)(ops.concatenate([start, move], axis=-1))
        step = keras.Model(start, latent_dense(inner, width, group)(latent_dense(inner, inner)(y)))
        for _ in range(steps):  # the same weights every time
            x = step(x)
        return x

    return apply`,
};
