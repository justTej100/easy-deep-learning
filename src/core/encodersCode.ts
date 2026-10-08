/** Python for the blocks in encoders.ts. */
export const ENCODERS_TORCH: Record<string, string> = {
  disentangled: `
class DisentangledLayer(nn.Module):
    """A transformer layer that compares words with words, words with distances and distances with words."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = nn.Linear(width, width), nn.Linear(width, width, bias=False), nn.Linear(width, width)
        self.far_q, self.far_k = nn.Linear(width, width), nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width)
        self.dense = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, x, table, gap):
        q, k, v, far_q, far_k = (t.unflatten(-1, (self.heads, -1)) for t in (self.q(x), self.k(x), self.v(x), self.far_q(table), self.far_k(table)))
        score = torch.einsum("bihs,bjhs->bhij", q, k)  # word and word
        score = score + torch.einsum("bihs,ijhs->bhij", q, far_k[gap])  # word and distance
        score = score + torch.einsum("bjhs,jihs->bhij", k, far_q[gap])  # distance and word
        share = (score / (3 * q.shape[-1]) ** 0.5).softmax(dim=-1)
        x = self.norm1(x + self.out(torch.einsum("bhij,bjhs->bihs", share, v).flatten(2)))
        return self.norm2(x + self.dense(x))


class DisentangledEncoder(nn.Module):
    """Transformer layers that keep content and distance apart, with one shared table of distances (DeBERTa)."""

    def __init__(self, width, layers, heads, inner, reach):
        super().__init__()
        self.reach = reach
        self.table = nn.Parameter(torch.randn(2 * reach, width) * 0.02)
        self.layers = nn.ModuleList(DisentangledLayer(width, heads, inner) for _ in range(layers))

    def forward(self, x):
        place = torch.arange(x.shape[1], device=x.device)
        gap = (place[:, None] - place + self.reach).clamp(0, 2 * self.reach - 1)
        for layer in self.layers:
            x = layer(x, self.table, gap)
        return x`,
  funnel: `
class FunnelLayer(nn.Module):
    """A transformer layer whose questions can come from a shorter text than its keys and values."""

    def __init__(self, width, heads, inner, shrink):
        super().__init__()
        self.heads, self.shrink = heads, shrink
        self.q, self.k, self.v = nn.Linear(width, width, bias=False), nn.Linear(width, width), nn.Linear(width, width)
        self.far = nn.Linear(width, width, bias=False)
        self.word_bias, self.far_bias = nn.Parameter(torch.zeros(heads, width // heads)), nn.Parameter(torch.zeros(heads, width // heads))
        self.out = nn.Linear(width, width)
        self.dense = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, x):
        _, steps, width = x.shape
        short = nn.functional.avg_pool1d(x.transpose(1, 2), self.shrink).transpose(1, 2)
        gap = self.shrink * torch.arange(short.shape[1], device=x.device)[:, None] - torch.arange(steps, device=x.device)
        angle = gap[..., None] / 10000 ** (torch.arange(0, width, 2, device=x.device) / width)
        waves = torch.cat([angle.sin(), angle.cos()], dim=-1)[..., :width]  # a pattern for every distance
        q, k, v, far = (t.unflatten(-1, (self.heads, -1)) for t in (self.q(short), self.k(x), self.v(x), self.far(waves)))
        score = torch.einsum("bihs,bjhs->bhij", q + self.word_bias, k) + torch.einsum("bihs,ijhs->bhij", q + self.far_bias, far)
        share = (score / q.shape[-1] ** 0.5).softmax(dim=-1)
        x = self.norm1(short + self.out(torch.einsum("bhij,bjhs->bihs", share, v).flatten(2)))
        return self.norm2(x + self.dense(x))


class FunnelBlock(nn.Sequential):
    """Transformer layers, the first of which makes the text shorter (Funnel-Transformer)."""

    def __init__(self, width, layers, heads, inner, shrink):
        super().__init__(*(FunnelLayer(width, heads, inner, 1 if i else shrink) for i in range(layers)))`,
  nystrom: `
class NystromAttention(nn.Module):
    """Attention worked out from a few landmarks, the averages of equal pieces of the text (Nystromformer)."""

    def __init__(self, width, heads, landmarks, kernel):
        super().__init__()
        self.heads, self.landmarks = heads, landmarks
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.near = nn.Conv2d(heads, heads, (kernel, 1), padding=(kernel // 2, 0), groups=heads, bias=False)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        scale = q.shape[-1] ** 0.5
        few_q, few_k = (t.unflatten(2, (self.landmarks, -1)).mean(dim=3) for t in (q, k))
        left = (q @ few_k.transpose(-1, -2) / scale).softmax(dim=-1)
        middle = (few_q @ few_k.transpose(-1, -2) / scale).softmax(dim=-1)
        right = (few_q @ k.transpose(-1, -2) / scale).softmax(dim=-1)
        found = left @ (self.invert(middle) @ (right @ v)) + self.near(v)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))

    def invert(self, a):
        """Get close to the inverse with multiplications only, in six rounds."""
        eye = torch.eye(a.shape[-1], device=a.device)
        guess = a.transpose(-1, -2) / (a.sum(dim=-1).amax(dim=-1) * a.sum(dim=-2).amax(dim=-1))[..., None, None]
        for _ in range(6):
            z = a @ guess
            guess = (13 * guess - guess @ z @ (z @ (z - 7 * eye) + 15 * eye)) / 4
        return guess`,
  modern_bert: `
class ModernBertLayer(nn.Module):
    """A transformer layer that reads both ways, with rotary positions, a gated dense part and no biases (ModernBERT)."""

    def __init__(self, width, heads, inner, reach):
        super().__init__()
        self.heads, self.reach = heads, reach
        self.norm1, self.norm2 = nn.LayerNorm(width, bias=False), nn.LayerNorm(width, bias=False)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.grow, self.shrink = nn.Linear(width, 2 * inner, bias=False), nn.Linear(inner, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        place, size = torch.arange(steps, device=x.device), q.shape[-1]
        base = 10_000 if self.reach else 160_000  # slower turns when looking at the whole text
        angle = place[:, None] / base ** (torch.arange(0, size, 2, device=x.device) / size)
        near = (place[:, None] - place).abs() <= self.reach if self.reach else None
        found = nn.functional.scaled_dot_product_attention(self.turn(q, angle), self.turn(k, angle), v, attn_mask=near)
        x = x + self.out(found.transpose(1, 2).reshape(batch, steps, width))
        value, gate = self.grow(self.norm2(x)).chunk(2, dim=-1)
        return x + self.shrink(nn.functional.gelu(value) * gate)

    def turn(self, t, angle):
        a, b = t.chunk(2, dim=-1)
        return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1)`,
};

export const ENCODERS_KERAS: Record<string, string> = {
  disentangled: `
@keras.saving.register_keras_serializable()
class SharedDistances(layers.Layer):
    """One learned vector for every distance, the same for every text."""

    def __init__(self, reach, **kwargs):
        super().__init__(**kwargs)
        self.reach = reach

    def build(self, x_shape):
        self.table = self.add_weight(shape=(2 * self.reach, x_shape[-1]), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return ops.convert_to_tensor(self.table)


def disentangled_encoder(width, depth, heads, inner, reach):
    """Transformer layers that keep content and distance apart, with one shared table of distances (DeBERTa)."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        table = SharedDistances(reach)(x)
        gap = np.clip(np.arange(steps)[:, None] - np.arange(steps) + reach, 0, 2 * reach - 1).astype("int32")
        for _ in range(depth):
            q, k, v = (ops.reshape(layers.Dense(width, use_bias=bias)(x), (-1, steps, heads, size)) for bias in (True, False, True))
            far_q, far_k = (ops.reshape(ops.take(layers.Dense(width, use_bias=bias)(table), gap, axis=0), (steps, steps, heads, size)) for bias in (True, False))
            score = ops.einsum("bihs,bjhs->bhij", q, k)  # word and word
            score = score + ops.einsum("bihs,ijhs->bhij", q, far_k)  # word and distance
            score = score + ops.einsum("bjhs,jihs->bhij", k, far_q)  # distance and word
            found = ops.einsum("bhij,bjhs->bihs", ops.softmax(score / (3 * size) ** 0.5), v)
            x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dense(width)(ops.reshape(found, (-1, steps, width))))
            x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dense(width)(layers.Dense(inner, activation="gelu")(x)))
        return x

    return apply`,
  funnel: `
@keras.saving.register_keras_serializable()
class DistanceScore(layers.Layer):
    """How well questions fit keys, by content and by how far apart they are."""

    def __init__(self, shrink, **kwargs):
        super().__init__(**kwargs)
        self.shrink = shrink

    def build(self, q_shape, k_shape):
        heads, size = q_shape[2], q_shape[3]
        self.word_bias = self.add_weight(shape=(heads, size), initializer="zeros")
        self.far_bias = self.add_weight(shape=(heads, size), initializer="zeros")
        self.far = self.add_weight(shape=(heads * size, heads * size), initializer="glorot_uniform")

    def call(self, q, k):
        short, steps, heads, size = q.shape[1], k.shape[1], q.shape[2], q.shape[3]
        width = heads * size
        gap = self.shrink * np.arange(short)[:, None] - np.arange(steps)
        angle = gap[..., None] / 10000 ** (np.arange(0, width, 2) / width)
        waves = np.concatenate([np.sin(angle), np.cos(angle)], axis=-1)[..., :width].astype("float32")  # a pattern for every distance
        far = ops.reshape(ops.matmul(waves, self.far), (short, steps, heads, size))
        return (ops.einsum("bihs,bjhs->bhij", q + self.word_bias, k) + ops.einsum("bihs,ijhs->bhij", q + self.far_bias, far)) / size**0.5


def funnel_block(width, depth, heads, inner, shrink):
    """Transformer layers, the first of which makes the text shorter (Funnel-Transformer)."""
    size = width // heads

    def apply(x):
        for i in range(depth):
            by = 1 if i else shrink
            short = layers.AveragePooling1D(by)(x) if by > 1 else x
            q = ops.reshape(layers.Dense(width, use_bias=False)(short), (-1, short.shape[1], heads, size))
            k, v = (ops.reshape(layers.Dense(width)(x), (-1, x.shape[1], heads, size)) for _ in range(2))
            found = ops.einsum("bhij,bjhs->bihs", ops.softmax(DistanceScore(by)(q, k)), v)
            x = layers.LayerNormalization(epsilon=1e-5)(short + layers.Dense(width)(ops.reshape(found, (-1, short.shape[1], width))))
            x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dense(width)(layers.Dense(inner, activation="gelu")(x)))
        return x

    return apply`,
  nystrom: `
def nearly_inverse(a, size):
    """Get close to the inverse of a table with multiplications only, in six rounds."""
    eye = np.eye(size, dtype="float32")
    most = ops.max(ops.sum(a, axis=-1), axis=-1) * ops.max(ops.sum(a, axis=-2), axis=-1)
    guess = ops.transpose(a, (0, 1, 3, 2)) / ops.expand_dims(ops.expand_dims(most, -1), -1)
    for _ in range(6):
        z = ops.matmul(a, guess)
        guess = (guess * 13 - ops.matmul(ops.matmul(guess, z), ops.matmul(z, z - 7 * eye) + 15 * eye)) / 4
    return guess


def nystrom_attention(width, heads, landmarks, kernel):
    """Attention worked out from a few landmarks, the averages of equal pieces of the text (Nystromformer)."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        x = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        q, k, v = (ops.reshape(t, (-1, steps, heads, size)) for t in ops.split(x, 3, axis=-1))
        near = layers.DepthwiseConv2D((kernel, 1), padding="same", use_bias=False)(ops.transpose(v, (0, 1, 3, 2)))  # one filter per head
        q, k, v = (ops.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
        few_q, few_k = (ops.mean(ops.reshape(t, (-1, heads, landmarks, steps // landmarks, size)), axis=3) for t in (q, k))
        compare = lambda a, b: ops.softmax(ops.matmul(a, ops.transpose(b, (0, 1, 3, 2))) / size**0.5)
        middle = nearly_inverse(compare(few_q, few_k), landmarks)
        found = ops.matmul(compare(q, few_k), ops.matmul(middle, ops.matmul(compare(few_q, k), v)))
        found = ops.transpose(found, (0, 2, 1, 3)) + ops.transpose(near, (0, 1, 3, 2))
        return layers.Dense(width)(ops.reshape(found, (-1, steps, width)))

    return apply`,
  modern_bert: `
def modern_bert_layer(width, heads, inner, reach):
    """A transformer layer that reads both ways, with rotary positions, a gated dense part and no biases (ModernBERT)."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        base = 10_000 if reach else 160_000  # slower turns when looking at the whole text
        angle = np.arange(steps)[:, None] / base ** (np.arange(0, size, 2) / size)
        cos, sin = np.cos(angle).astype("float32"), np.sin(angle).astype("float32")
        apart = np.abs(np.arange(steps)[:, None] - np.arange(steps))
        hidden = np.where(apart > reach, 1e9 if reach else 0, 0).astype("float32")

        def turn(t):
            a, b = ops.split(t, 2, axis=-1)
            return ops.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

        looked = layers.Dense(3 * width, use_bias=False)(layers.LayerNormalization(epsilon=1e-5, center=False)(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in ops.split(looked, 3, axis=-1))
        score = ops.matmul(turn(q), ops.transpose(turn(k), (0, 1, 3, 2))) / size**0.5
        found = ops.matmul(ops.softmax(score - hidden), v)
        x = x + layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))
        value, gate = ops.split(layers.Dense(2 * inner, use_bias=False)(layers.LayerNormalization(epsilon=1e-5, center=False)(x)), 2, axis=-1)
        return x + layers.Dense(width, use_bias=False)(ops.gelu(value, approximate=False) * gate)

    return apply`,
};
