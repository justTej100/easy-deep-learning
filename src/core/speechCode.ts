/** Python for the blocks in speech.ts. */
export const SPEECH_TORCH: Record<string, string> = {
  speech_parts: `
class HalfStep(nn.Module):
    """A dense network whose result is added at half strength. Speech blocks have one at each end."""

    def __init__(self, width, inner):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner), nn.SiLU(), nn.Linear(inner, width))

    def forward(self, x):
        return x + 0.5 * self.body(x)


class DistanceAttention(nn.Module):
    """Attention that knows how far apart two steps are, as in Transformer-XL."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm, self.qkv, self.out = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.far = nn.Linear(width, width, bias=False)
        self.lean_key = nn.Parameter(torch.zeros(heads, width // heads))  # what every question asks for anyway
        self.lean_far = nn.Parameter(torch.zeros(heads, width // heads))  # and how near it likes the answer

    def forward(self, x):
        steps, width = x.shape[1:]
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        speed = 10000 ** (-torch.arange(0, width, 2, device=x.device) / width)
        angle = torch.arange(1 - steps, steps, device=x.device)[:, None] * speed
        far = self.far(torch.cat([angle.sin(), angle.cos()], dim=1)[:, :width]).unflatten(-1, (self.heads, -1))
        place = torch.arange(steps, device=x.device)
        far = far[place[:, None] - place + steps - 1]  # one vector for every pair of steps
        scores = torch.einsum("bqhs,bkhs->bhqk", q + self.lean_key, k) + torch.einsum("bqhs,qkhs->bhqk", q + self.lean_far, far)
        share = (scores / q.shape[-1] ** 0.5).softmax(dim=-1)
        return self.out(torch.einsum("bhqk,bkhs->bqhs", share, v).flatten(2))`,
  conformer: `
class ConformerBlock(nn.Module):
    """Attention for the far view, then a filter for the near one, between two dense networks."""

    def __init__(self, width, heads, inner, kernel):
        super().__init__()
        self.first, self.last = HalfStep(width, inner), HalfStep(width, inner)
        self.look = DistanceAttention(width, heads)
        self.gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GLU())
        self.near = nn.Conv1d(width, width, kernel, padding="same", groups=width)
        self.mix = nn.Sequential(nn.BatchNorm1d(width), nn.SiLU(), nn.Conv1d(width, width, 1))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        x = self.first(x)
        x = x + self.look(x)
        x = x + self.mix(self.near(self.gate(x).transpose(1, 2))).transpose(1, 2)
        return self.norm(self.last(x))`,
  e_branchformer: `
class EBranchformerBlock(nn.Module):
    """Attention and a gated filter side by side, merged by another filter."""

    def __init__(self, width, heads, inner, gated, kernel):
        super().__init__()
        self.first, self.last = HalfStep(width, inner), HalfStep(width, inner)
        self.look = DistanceAttention(width, heads)
        self.up = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, gated), nn.GELU())
        self.level, self.down = nn.LayerNorm(gated // 2), nn.Linear(gated // 2, width)
        self.near = nn.Conv1d(gated // 2, gated // 2, kernel, padding="same", groups=gated // 2)
        nn.init.normal_(self.near.weight, std=1e-6)  # starts with every gate open
        nn.init.ones_(self.near.bias)
        self.blend = nn.Conv1d(2 * width, 2 * width, kernel, padding="same", groups=2 * width)
        self.merge, self.norm = nn.Linear(2 * width, width), nn.LayerNorm(width)

    def forward(self, x):
        x = self.first(x)
        value, gate = self.up(x).chunk(2, dim=-1)
        near = self.down(value * self.near(self.level(gate).transpose(1, 2)).transpose(1, 2))
        found = torch.cat([self.look(x), near], dim=-1)
        x = x + self.merge(found + self.blend(found.transpose(1, 2)).transpose(1, 2))
        return self.norm(self.last(x))`,
  whisper_encoder: `
class WhisperLayer(nn.Module):
    """Every step looks at every step, then a dense network. Keys have no bias, as in Whisper."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm, self.query, self.value = nn.LayerNorm(width), nn.Linear(width, width), nn.Linear(width, width)
        self.key, self.out = nn.Linear(width, width, bias=False), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        y = self.norm(x)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (self.query(y), self.key(y), self.value(y)))
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.dense(x)


class WhisperEncoder(nn.Sequential):
    """The layers of the half of Whisper that listens."""

    def __init__(self, width, heads, depth):
        super().__init__(*[WhisperLayer(width, heads) for _ in range(depth)])`,
  speaker_block: `
class SpeakerBlock(nn.Module):
    """Groups of features filtered in a chain, then turned up or down: the SE-Res2Block of ECAPA-TDNN."""

    def __init__(self, width, gap, groups, kernel, squeeze):
        super().__init__()
        self.groups, part = groups, width // groups

        def heard(size, kernel=1):
            return nn.Sequential(nn.Conv1d(size, size, kernel, padding="same", dilation=gap), nn.ReLU(), nn.BatchNorm1d(size))

        self.before, self.after = heard(width), heard(width)
        self.chain = nn.ModuleList([heard(part, kernel) for _ in range(groups - 1)])
        self.volume = nn.Sequential(nn.Linear(width, squeeze), nn.ReLU(), nn.Linear(squeeze, width), nn.Sigmoid())

    def forward(self, x):
        first, *rest = self.before(x.transpose(1, 2)).chunk(self.groups, dim=1)
        done, y = [first], 0
        for part, step in zip(rest, self.chain):
            y = step(part + y)  # each group also hears the one before
            done.append(y)
        y = self.after(torch.cat(done, dim=1)).transpose(1, 2)
        return x + y * self.volume(y.mean(dim=1, keepdim=True))`,
  statistics_pooling: `
class StatisticsPooling(nn.Module):
    """The average and spread of every feature, where each feature picks the steps that count."""

    def __init__(self, width, size):
        super().__init__()
        self.look, self.score = nn.Linear(3 * width, size), nn.Linear(size, width)

    def measure(self, x, share):
        mean = (share * x).sum(dim=1, keepdim=True)
        spread = (share * x**2).sum(dim=1, keepdim=True) - mean**2
        return mean, spread.clamp(min=1e-6).sqrt()

    def forward(self, x):
        overall = [t.expand_as(x) for t in self.measure(x, 1 / x.shape[1])]  # every step knows the whole recording
        share = self.score(torch.tanh(self.look(torch.cat([x, *overall], dim=-1)))).softmax(dim=1)
        return torch.cat(self.measure(x, share), dim=-1).flatten(1)`,
};

export const SPEECH_KERAS: Record<string, string> = {
  speech_parts: `
def half_step(width, inner):
    """A dense network whose result is added at half strength. Speech blocks have one at each end."""

    def apply(x):
        y = layers.Dense(inner, activation="silu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return x + 0.5 * layers.Dense(width)(y)

    return apply


@keras.saving.register_keras_serializable()
class DistanceLook(layers.Layer):
    """Compare questions with keys and with how far apart the steps are, then add up the values."""

    def __init__(self, heads, **kwargs):
        super().__init__(**kwargs)
        self.heads = heads

    def build(self, shape):
        width = shape[-1] // 3
        self.far = self.add_weight(shape=(width, width))
        self.lean_key = self.add_weight(shape=(self.heads, width // self.heads), initializer="zeros")  # what every question asks for anyway
        self.lean_far = self.add_weight(shape=(self.heads, width // self.heads), initializer="zeros")  # and how near it likes the answer

    def call(self, x):
        steps, width = x.shape[1], x.shape[2] // 3
        size = width // self.heads
        q, k, v = (ops.reshape(t, (-1, steps, self.heads, size)) for t in ops.split(x, 3, axis=-1))
        angle = np.arange(1 - steps, steps)[:, None] * 10000.0 ** (-np.arange(0, width, 2) / width)
        waves = np.concatenate([np.sin(angle), np.cos(angle)], axis=1)[:, :width].astype("float32")
        far = ops.reshape(ops.matmul(waves, self.far), (2 * steps - 1, self.heads, size))
        far = ops.take(far, np.arange(steps)[:, None] - np.arange(steps) + steps - 1, axis=0)  # one vector for every pair of steps
        scores = ops.einsum("bqhs,bkhs->bhqk", q + self.lean_key, k) + ops.einsum("bqhs,qkhs->bhqk", q + self.lean_far, far)
        found = ops.einsum("bhqk,bkhs->bqhs", ops.softmax(scores / size**0.5), v)
        return ops.reshape(found, (-1, steps, width))


def distance_attention(width, heads):
    """Attention that knows how far apart two steps are, as in Transformer-XL."""

    def apply(x):
        looks = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Dense(width)(DistanceLook(heads)(looks))

    return apply`,
  conformer: `
def conformer_block(width, heads, inner, kernel):
    """Attention for the far view, then a filter for the near one, between two dense networks."""

    def apply(x):
        x = half_step(width, inner)(x)
        x = x + distance_attention(width, heads)(x)
        value, gate = ops.split(layers.Dense(2 * width)(layers.LayerNormalization(epsilon=1e-5)(x)), 2, axis=-1)
        near = layers.DepthwiseConv1D(kernel, padding="same")(value * ops.sigmoid(gate))
        near = layers.Activation("silu")(layers.BatchNormalization()(near))
        x = x + layers.Dense(width)(near)
        return layers.LayerNormalization(epsilon=1e-5)(half_step(width, inner)(x))

    return apply`,
  e_branchformer: `
def e_branchformer_block(width, heads, inner, gated, kernel):
    """Attention and a gated filter side by side, merged by another filter."""

    def apply(x):
        x = half_step(width, inner)(x)
        value, gate = ops.split(layers.Dense(gated, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x)), 2, axis=-1)
        small = keras.initializers.RandomNormal(stddev=1e-6)  # starts with every gate open
        near = layers.DepthwiseConv1D(kernel, padding="same", depthwise_initializer=small, bias_initializer="ones")
        near = layers.Dense(width)(value * near(layers.LayerNormalization(epsilon=1e-5)(gate)))
        found = layers.Concatenate()([distance_attention(width, heads)(x), near])
        x = x + layers.Dense(width)(found + layers.DepthwiseConv1D(kernel, padding="same")(found))
        return layers.LayerNormalization(epsilon=1e-5)(half_step(width, inner)(x))

    return apply`,
  whisper_encoder: `
def whisper_encoder(width, heads, depth):
    """The layers of the half of Whisper that listens. Keys have no bias."""

    def split(x):
        return ops.transpose(ops.reshape(x, (-1, x.shape[1], heads, width // heads)), (0, 2, 1, 3))

    def apply(x):
        for _ in range(depth):
            y = layers.LayerNormalization(epsilon=1e-5)(x)
            q, k, v = split(layers.Dense(width)(y)), split(layers.Dense(width, use_bias=False)(y)), split(layers.Dense(width)(y))
            share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / (width // heads) ** 0.5)
            found = ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, x.shape[1], width))
            x = x + layers.Dense(width)(found)
            y = layers.Dense(4 * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
            x = x + layers.Dense(width)(y)
        return x

    return apply`,
  speaker_block: `
def speaker_block(width, gap, groups, kernel, squeeze):
    """Groups of features filtered in a chain, then turned up or down: the SE-Res2Block of ECAPA-TDNN."""

    def heard(size, kernel=1):
        return lambda x: layers.BatchNormalization()(layers.Conv1D(size, kernel, padding="same", dilation_rate=gap, activation="relu")(x))

    def apply(x):
        first, *rest = ops.split(heard(width)(x), groups, axis=-1)
        done, y = [first], 0
        for part in rest:
            y = heard(width // groups, kernel)(part + y)  # each group also hears the one before
            done.append(y)
        y = heard(width)(layers.Concatenate()(done))
        volume = layers.Dense(squeeze, activation="relu")(ops.mean(y, axis=1, keepdims=True))
        return x + y * layers.Dense(width, activation="sigmoid")(volume)

    return apply`,
  statistics_pooling: `
def statistics_pooling(width, size):
    """The average and spread of every feature, where each feature picks the steps that count."""

    def measure(x, share):
        mean = ops.sum(share * x, axis=1, keepdims=True)
        spread = ops.sum(share * ops.square(x), axis=1, keepdims=True) - ops.square(mean)
        return mean, ops.sqrt(ops.maximum(spread, 1e-6))

    def apply(x):
        steps = x.shape[1]
        overall = [ops.repeat(t, steps, axis=1) for t in measure(x, 1 / steps)]  # every step knows the whole recording
        seen = layers.Dense(size, activation="tanh")(layers.Concatenate()([x, *overall]))
        share = ops.softmax(layers.Dense(width)(seen), axis=1)
        return ops.reshape(layers.Concatenate()(list(measure(x, share))), (-1, 2 * width))

    return apply`,
};
