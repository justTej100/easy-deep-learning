/** Python for the blocks in pictures.ts. */
export const PICTURES_TORCH: Record<string, string> = {
  segformer: `
class SegFormerBlock(nn.Module):
    """Every spot looks at a shrunken copy of the picture. The dense part has a small filter inside."""

    def __init__(self, width, heads, shrink):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.small = nn.Conv2d(width, width, shrink, shrink) if shrink > 1 else None
        self.level = nn.LayerNorm(width) if shrink > 1 else nn.Identity()
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.near = nn.Conv2d(4 * width, 4 * width, 3, padding=1, groups=4 * width)

    def forward(self, x):  # channels come last here
        def split(t):
            return t.reshape(t.shape[0], -1, self.heads, t.shape[-1] // self.heads).transpose(1, 2)

        y = self.norm1(x)
        copy = y if self.small is None else self.small(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        k, v = self.kv(self.level(copy)).chunk(2, dim=-1)
        found = nn.functional.scaled_dot_product_attention(split(self.q(y)), split(k), split(v))
        x = x + self.out(found.transpose(1, 2).reshape(x.shape))
        y = self.near(self.up(self.norm2(x)).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # also tells spots where they are
        return x + self.down(nn.functional.gelu(y))


class SegFormerStage(nn.Module):
    """Shrink the picture with overlapping tiles, then run a few blocks, as in SegFormer."""

    def __init__(self, inputs, outputs, kernel, stride, heads, shrink, layers):
        super().__init__()
        self.tiles, self.level = nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2), nn.LayerNorm(outputs)
        self.blocks = nn.Sequential(*(SegFormerBlock(outputs, heads, shrink) for _ in range(layers)))
        self.last = nn.LayerNorm(outputs, eps=1e-6)

    def forward(self, x):
        x = self.level(self.tiles(x).permute(0, 2, 3, 1))
        return self.last(self.blocks(x)).permute(0, 3, 1, 2)`,
  quiet_start: `
class QuietStart(nn.Module):
    """One volume dial per channel, almost silent at first (LayerScale)."""

    def __init__(self, width):
        super().__init__()
        self.dial = nn.Parameter(torch.full((width,), 1e-5))

    def forward(self, x):
        return x * self.dial


def quiet_dense(width, inner):
    """Norm, a dense part and a volume dial."""
    return nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width), QuietStart(width))`,
  talking: `
class TalkingHeads(nn.Module):
    """Attention whose heads share what they see before and after choosing where to look, as in CaiT."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads = heads
        self.norm, self.qkv, self.out = nn.LayerNorm(width, eps=1e-6), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.before, self.after = nn.Linear(heads, heads), nn.Linear(heads, heads)
        self.dial, self.dense = QuietStart(width), quiet_dense(width, inner)

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
        share = self.before(scores.permute(0, 2, 3, 1)).softmax(dim=-2)  # heads are last, so the tiles looked at are second to last
        found = self.after(share).permute(0, 3, 1, 2) @ v
        x = x + self.dial(self.out(found.transpose(1, 2).flatten(2)))
        return x + self.dense(x)`,
  class_attention: `
class ClassLook(nn.Module):
    """The answer vector looks at itself and at every tile."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width, eps=1e-6)
        self.q, self.k, self.v, self.out = (nn.Linear(width, width) for _ in range(4))
        self.dial, self.dense = QuietStart(width), quiet_dense(width, inner)

    def forward(self, answer, x):
        seen = self.norm(torch.cat([answer, x], dim=1))
        parts = self.q(seen[:, :1]), self.k(seen), self.v(seen)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in parts)
        found = nn.functional.scaled_dot_product_attention(q, k, v)
        answer = answer + self.dial(self.out(found.transpose(1, 2).flatten(2)))
        return answer + self.dense(answer)


class ClassAttention(nn.Module):
    """One learned vector collects the answer from the tiles, as in CaiT."""

    def __init__(self, width, layers, heads, inner):
        super().__init__()
        self.answer = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.layers = nn.ModuleList(ClassLook(width, heads, inner) for _ in range(layers))

    def forward(self, x):
        answer = self.answer.expand(x.shape[0], -1, -1)
        for layer in self.layers:
            answer = layer(answer, x)
        return answer[:, 0]`,
  mobilevit: `
class SpotTransformer(nn.Module):
    """Attention and a dense part, with the norm before each."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner), nn.SiLU(), nn.Linear(inner, width))

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.dense(x)


class MobileViTBlock(nn.Module):
    """Filters for what is near, a transformer for what is far, then both are merged."""

    def __init__(self, channels, width, heads, inner, layers, patch):
        super().__init__()
        self.patch = patch
        self.near = nn.Sequential(conv_norm(channels, channels, 3), nn.SiLU(), nn.Conv2d(channels, width, 1, bias=False))
        self.far = nn.Sequential(*(SpotTransformer(width, heads, inner) for _ in range(layers)), nn.LayerNorm(width))
        self.back = nn.Sequential(conv_norm(width, channels), nn.SiLU())
        self.merge = nn.Sequential(conv_norm(2 * channels, channels, 3), nn.SiLU())

    def forward(self, x):
        y, p = self.near(x), self.patch
        batch, width, high, wide = y.shape
        y = y.reshape(batch, width, high // p, p, wide // p, p).permute(0, 3, 5, 2, 4, 1)
        y = self.far(y.reshape(batch * p * p, -1, width))  # one sequence for every place inside a tile
        y = y.reshape(batch, p, p, high // p, wide // p, width).permute(0, 5, 3, 1, 4, 2).reshape(batch, width, high, wide)
        return self.merge(torch.cat([x, self.back(y)], dim=1))`,
  attention_gate: `
class AttentionGate(nn.Module):
    """Deeper maps decide which places of the detailed maps get through, as in Attention U-Net."""

    def __init__(self, detail, guide, inner, scale):
        super().__init__()
        self.look = nn.Conv2d(detail, inner, scale, scale, bias=False)
        self.ask, self.score = nn.Conv2d(guide, inner, 1), nn.Conv2d(inner, 1, 1)
        self.out = nn.Sequential(nn.Conv2d(detail, detail, 1), nn.BatchNorm2d(detail))

    def forward(self, x, guide):
        share = torch.sigmoid(self.score(torch.relu(self.look(x) + self.ask(guide))))
        share = nn.functional.interpolate(share, size=x.shape[2:], mode="bilinear")
        return self.out(x * share)`,
  codebook: `
class Codebook(nn.Module):
    """Swap every vector for the closest one on a list, as in VQ-VAE. The list follows the data as a running average."""

    def __init__(self, width, codes):
        super().__init__()
        self.register_buffer("codes", torch.randn(codes, width))
        self.register_buffer("count", torch.ones(codes))
        self.register_buffer("total", self.codes.clone())

    def forward(self, x):
        flat = x.detach().movedim(1, -1).flatten(0, 2)
        pick = torch.cdist(flat, self.codes).argmin(dim=1)
        found = self.codes[pick].view(x.shape[0], *x.shape[2:], -1).movedim(-1, 1)
        if self.training:  # move every code toward the average of the vectors that chose it
            chosen = nn.functional.one_hot(pick, len(self.codes)).to(flat.dtype)
            self.count.lerp_(chosen.sum(dim=0), 0.01)
            self.total.lerp_(chosen.T @ flat, 0.01)
            self.codes.copy_(self.total / (self.count[:, None] + 1e-5))
        return found + x - x.detach()  # the choice has no slope, so the training signal skips it`,
  residual_group: `
class ChannelBlock(nn.Module):
    """Two filters, a dial per channel and a skip connection."""

    def __init__(self, width, small):
        super().__init__()
        self.steps = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), SqueezeExcite(width, small))

    def forward(self, x):
        return x + self.steps(x)


class ResidualGroup(nn.Module):
    """A row of blocks with one more skip connection around all of them, as in RCAN."""

    def __init__(self, width, blocks, small):
        super().__init__()
        self.steps = nn.Sequential(*(ChannelBlock(width, small) for _ in range(blocks)), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x + self.steps(x)`,
  restormer: `
class RestormerBlock(nn.Module):
    """Channels look at channels, then a gated part with small filters."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.warmth = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Sequential(nn.Conv2d(width, 3 * width, 1, bias=False), nn.Conv2d(3 * width, 3 * width, 3, padding=1, groups=3 * width, bias=False))
        self.up = nn.Sequential(nn.Conv2d(width, 2 * inner, 1, bias=False), nn.Conv2d(2 * inner, 2 * inner, 3, padding=1, groups=2 * inner, bias=False))
        self.out, self.down = nn.Conv2d(width, width, 1, bias=False), nn.Conv2d(inner, width, 1, bias=False)

    def forward(self, x):
        parts = self.qkv(self.norm1(x.movedim(1, -1)).movedim(-1, 1)).chunk(3, dim=1)
        q, k, v = (t.reshape(t.shape[0], len(self.warmth), -1, t.shape[2] * t.shape[3]) for t in parts)
        q, k = nn.functional.normalize(q, dim=-1), nn.functional.normalize(k, dim=-1)
        share = (q @ k.transpose(-1, -2) * self.warmth).softmax(dim=-1)  # channels by channels
        x = x + self.out((share @ v).reshape(x.shape))
        gate, value = self.up(self.norm2(x.movedim(1, -1)).movedim(-1, 1)).chunk(2, dim=1)
        return x + self.down(nn.functional.gelu(gate) * value)


class Restormer(nn.Sequential):
    """A few Restormer blocks in a row."""

    def __init__(self, width, heads, inner, layers):
        super().__init__(*(RestormerBlock(width, heads, inner) for _ in range(layers)))`,
  latent_reader: `
class ReaderLayer(nn.Module):
    """One set of vectors looks things up in another, or in itself, then a dense part."""

    def __init__(self, width, source, heads):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.level = nn.LayerNorm(source) if source else None
        size = source or width  # both are compared at the width of what is read
        self.q, self.k, self.v, self.out = nn.Linear(width, size), nn.Linear(size, size), nn.Linear(size, size), nn.Linear(size, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x, source=None):
        y = self.norm(x)
        seen = y if source is None else self.level(source)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (self.q(y), self.k(seen), self.v(seen)))
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.dense(x)


class LatentReader(nn.Module):
    """A few learned vectors read the input, think, and read again with the same weights, as in Perceiver."""

    def __init__(self, inputs, latents, width, heads, layers, rounds):
        super().__init__()
        self.rounds, self.start = rounds, nn.Parameter(torch.randn(1, latents, width) * 0.02)
        self.read = ReaderLayer(width, inputs, 1)
        self.think = nn.Sequential(*(ReaderLayer(width, None, heads) for _ in range(layers)))

    def forward(self, x):
        notes = self.start.expand(x.shape[0], -1, -1)
        for _ in range(self.rounds):
            notes = self.think(self.read(notes, x))
        return notes`,
};

export const PICTURES_KERAS: Record<string, string> = {
  attend: `
def attend(q, k, v, heads):
    """Compare every question with every key and add up the values that fit."""
    size = q.shape[-1] // heads
    q, k, v = (ops.transpose(ops.reshape(t, (-1, t.shape[1], heads, size)), (0, 2, 1, 3)) for t in (q, k, v))
    share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5)
    return ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, q.shape[2], heads * size))`,
  segformer: `
def segformer_stage(outputs, kernel, stride, heads, shrink, layers):
    """Shrink the picture, then run blocks in which every spot looks at a smaller copy, as in SegFormer."""
    dense, conv = keras.layers.Dense, keras.layers.Conv2D

    def level(x, epsilon=1e-6):
        return keras.layers.LayerNormalization(epsilon=epsilon)(x)

    def look(x):
        copy = level(conv(outputs, shrink, strides=shrink)(x), 1e-5) if shrink > 1 else x
        k, v = ops.split(dense(2 * outputs)(copy), 2, axis=-1)
        q, k, v = (ops.reshape(t, (-1, t.shape[1] * t.shape[2], outputs)) for t in (dense(outputs)(x), k, v))
        return dense(outputs)(ops.reshape(attend(q, k, v, heads), (-1, *x.shape[1:])))

    def think(x):  # the small filter also tells spots where they are
        x = keras.layers.DepthwiseConv2D(3, padding="same")(dense(4 * outputs)(x))
        return dense(outputs)(ops.gelu(x, approximate=False))

    def apply(x):
        x = level(conv(outputs, kernel, strides=stride, padding="same")(x), 1e-5)
        for _ in range(layers):
            x = x + look(level(x))
            x = x + think(level(x))
        return level(x)

    return apply`,
  quiet_start: `
@keras.saving.register_keras_serializable()
class QuietStart(layers.Layer):
    """One volume dial per channel, almost silent at first (LayerScale)."""

    def build(self, shape):
        self.dial = self.add_weight(shape=shape[-1:], initializer=keras.initializers.Constant(1e-5))

    def call(self, x):
        return x * self.dial


def quiet_dense(inner):
    """Norm, a dense part and a volume dial."""

    def apply(x):
        y = layers.Dense(inner, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(x))
        return QuietStart()(layers.Dense(x.shape[-1])(y))

    return apply`,
  talking: `
def talking_heads(heads, inner):
    """Attention whose heads share what they see before and after choosing where to look, as in CaiT."""

    def apply(x):
        steps, width = x.shape[1:]
        y = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-6)(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3)) for t in ops.split(y, 3, axis=-1))
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / (width // heads) ** 0.5
        scores = layers.Dense(heads)(ops.transpose(scores, (0, 2, 3, 1)))
        share = layers.Dense(heads)(ops.softmax(scores, axis=-2))  # heads are last, the tiles looked at second to last
        found = ops.transpose(ops.matmul(ops.transpose(share, (0, 3, 1, 2)), v), (0, 2, 1, 3))
        x = x + QuietStart()(layers.Dense(width)(ops.reshape(found, (-1, steps, width))))
        return x + quiet_dense(inner)(x)

    return apply`,
  learned_start: `
@keras.saving.register_keras_serializable()
class LearnedStart(layers.Layer):
    """A few learned vectors, the same for every example."""

    def __init__(self, count, width, **kwargs):
        super().__init__(**kwargs)
        self.count, self.width = count, width

    def build(self, shape):
        self.start = self.add_weight(shape=(self.count, self.width), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return ops.zeros_like(x[:, :1, :1]) + self.start

    def get_config(self):
        return {**super().get_config(), "count": self.count, "width": self.width}`,
  class_attention: `
def class_attention(layers, heads, inner):
    """One learned vector collects the answer from the tiles, as in CaiT."""
    dense = keras.layers.Dense

    def apply(x):
        width = x.shape[-1]
        answer = LearnedStart(1, width)(x)
        for _ in range(layers):
            seen = keras.layers.LayerNormalization(epsilon=1e-6)(ops.concatenate([answer, x], axis=1))
            found = attend(dense(width)(seen[:, :1]), dense(width)(seen), dense(width)(seen), heads)
            answer = answer + QuietStart()(dense(width)(found))
            answer = answer + quiet_dense(inner)(answer)
        return answer[:, 0]

    return apply`,
  mobilevit: `
def mobilevit_block(width, heads, inner, layers, patch):
    """Filters for what is near, a transformer for what is far, then both are merged."""
    dense = keras.layers.Dense

    def level(x):
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    def apply(x):
        _, high, wide, channels = x.shape
        rows, columns = high // patch, wide // patch
        y = dense(width, use_bias=False)(conv_norm(channels, 3, act="silu")(x))
        y = ops.transpose(ops.reshape(y, (-1, rows, patch, columns, patch, width)), (0, 2, 4, 1, 3, 5))
        y = ops.reshape(y, (-1, rows * columns, width))  # one sequence for every place inside a tile
        for _ in range(layers):
            y = y + dense(width)(attend(*ops.split(dense(3 * width)(level(y)), 3, axis=-1), heads))
            y = y + dense(width)(dense(inner, activation="silu")(level(y)))
        y = ops.transpose(ops.reshape(level(y), (-1, patch, patch, rows, columns, width)), (0, 3, 1, 4, 2, 5))
        y = conv_norm(channels, act="silu")(ops.reshape(y, (-1, high, wide, width)))
        return conv_norm(channels, 3, act="silu")(ops.concatenate([x, y], axis=-1))

    return apply`,
  attention_gate: `
def attention_gate(inner, scale):
    """Deeper maps decide which places of the detailed maps get through, as in Attention U-Net."""

    def apply(x, guide):
        look = layers.Conv2D(inner, scale, strides=scale, use_bias=False)(x)
        share = layers.Conv2D(1, 1, activation="sigmoid")(ops.relu(look + layers.Conv2D(inner, 1)(guide)))
        share = layers.UpSampling2D(scale, interpolation="bilinear")(share)
        return layers.BatchNormalization()(layers.Conv2D(x.shape[-1], 1)(x * share))

    return apply`,
  codebook: `
@keras.saving.register_keras_serializable()
class Codebook(layers.Layer):
    """Swap every vector for the closest one on a list, as in VQ-VAE. The list follows the data as a running average."""

    def __init__(self, amount, **kwargs):
        super().__init__(**kwargs)
        self.amount = amount

    def build(self, shape):
        size = (self.amount, shape[-1])
        self.codes = self.add_weight(shape=size, initializer=keras.initializers.RandomNormal(stddev=1.0), trainable=False)
        self.count = self.add_weight(shape=(self.amount,), initializer="ones", trainable=False)
        self.total = self.add_weight(shape=size, initializer="zeros", trainable=False)
        self.total.assign(self.codes)

    def call(self, x, training=None):
        flat = ops.reshape(ops.stop_gradient(x), (-1, x.shape[-1]))
        far = ops.sum(ops.square(self.codes), axis=-1) - 2 * ops.matmul(flat, ops.transpose(self.codes))  # squared distance, up to a constant
        pick = ops.argmin(far, axis=-1)
        found = ops.reshape(ops.take(self.codes, pick, axis=0), (-1, *x.shape[1:]))
        if training:  # move every code toward the average of the vectors that chose it
            chosen = ops.one_hot(pick, self.amount)
            self.count.assign(0.99 * self.count + 0.01 * ops.sum(chosen, axis=0))
            self.total.assign(0.99 * self.total + 0.01 * ops.matmul(ops.transpose(chosen), flat))
            self.codes.assign(self.total / (ops.expand_dims(self.count, -1) + 1e-5))
        return found + x - ops.stop_gradient(x)  # the choice has no slope, so the training signal skips it

    def get_config(self):
        return {**super().get_config(), "amount": self.amount}`,
  residual_group: `
def residual_group(blocks, small):
    """A row of small blocks, each with a skip connection, and one more around all of them, as in RCAN."""

    def apply(x):
        def conv(act=None):
            return layers.Conv2D(x.shape[-1], 3, padding="same", activation=act)

        y = x
        for _ in range(blocks):
            y = layers.Add()([y, squeeze_excite(small)(conv()(conv("relu")(y)))])
        return layers.Add()([x, conv()(y)])

    return apply`,
  restormer: `
@keras.saving.register_keras_serializable()
class ChannelLook(layers.Layer):
    """Channels look at channels. Each head learns how picky it is."""

    def __init__(self, heads, **kwargs):
        super().__init__(**kwargs)
        self.heads = heads

    def build(self, shape):
        self.warmth = self.add_weight(shape=(self.heads, 1, 1), initializer="ones")

    def call(self, x):
        _, high, wide, three = x.shape
        size = three // 3 // self.heads
        x = ops.reshape(x, (-1, high * wide, 3, self.heads, size))
        q, k, v = (ops.transpose(x[:, :, i], (0, 2, 3, 1)) for i in range(3))
        q, k = (t / ops.sqrt(ops.sum(ops.square(t), axis=-1, keepdims=True) + 1e-12) for t in (q, k))
        share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * self.warmth)  # channels by channels
        return ops.reshape(ops.transpose(ops.matmul(share, v), (0, 3, 1, 2)), (-1, high, wide, three // 3))

    def get_config(self):
        return {**super().get_config(), "heads": self.heads}


def restormer(heads, inner, layers):
    """Blocks in which channels look at channels, followed by a gated part with small filters."""

    def filters(x, outputs):  # mix the channels, then look at the neighbors
        x = keras.layers.Dense(outputs, use_bias=False)(keras.layers.LayerNormalization(epsilon=1e-5)(x))
        return keras.layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)

    def apply(x):
        width = x.shape[-1]
        for _ in range(layers):
            x = x + keras.layers.Dense(width, use_bias=False)(ChannelLook(heads)(filters(x, 3 * width)))
            gate, value = ops.split(filters(x, 2 * inner), 2, axis=-1)
            x = x + keras.layers.Dense(width, use_bias=False)(ops.gelu(gate, approximate=False) * value)
        return x

    return apply`,
  latent_reader: `
def latent_reader(latents, width, heads, layers, rounds):
    """A few learned vectors read the input, think, and read again with the same weights, as in Perceiver."""
    dense = keras.layers.Dense

    def level(x):
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    def look(notes, source, heads):  # without a source, the vectors look at each other
        y = level(notes)
        seen = y if source is None else level(source)
        size = seen.shape[-1]  # both are compared at the width of what is read
        notes = notes + dense(width)(attend(dense(size)(y), dense(size)(seen), dense(size)(seen), heads))
        return notes + dense(width)(dense(width, activation="gelu")(level(notes)))

    def apply(x):
        start, source = keras.Input((latents, width)), keras.Input(x.shape[1:])
        notes = look(start, source, 1)
        for _ in range(layers):
            notes = look(notes, None, heads)
        block = keras.Model([start, source], notes)
        notes = LearnedStart(latents, width)(x)
        for _ in range(rounds):
            notes = block([notes, x])
        return notes

    return apply`,
};
