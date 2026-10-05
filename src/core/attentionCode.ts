/** Python for the blocks in attention.ts. */
export const ATTENTION_TORCH: Record<string, string> = {
  alibi: `
class AlibiAttention(nn.Module):
    """Causal attention that takes points off for distance instead of marking positions (ALiBi)."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        whole = 2 ** (heads.bit_length() - 1)  # each head has its own slope, from steep to nearly flat
        slopes = [2 ** (-8 * (i + 1) / whole) for i in range(whole)] + [2 ** (-4 * (i + 1) / whole) for i in range(0, 2 * whole, 2)]
        self.register_buffer("slopes", torch.tensor(slopes[:heads])[:, None, None])

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        place = torch.arange(steps, device=x.device)
        age = place[:, None] - place
        penalty = (-self.slopes * age).masked_fill(age < 0, float("-inf"))  # later steps stay hidden
        found = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=penalty)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  sparse: `
class SparseAttention(nn.Module):
    """Causal attention to a chosen few of the earlier steps: nearby ones, or one in every few."""

    def __init__(self, width, heads, pattern, near, gap=1):
        super().__init__()
        self.heads, self.pattern, self.near, self.gap = heads, pattern, near, gap
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        place = torch.arange(steps, device=x.device)
        age = place[:, None] - place
        if self.pattern == "blocks":  # its own block, or the last quarter of every block
            block = place // self.near
            close, far = block[:, None] == block, (place % self.near >= self.near - max(1, self.near // 4)) | (age == 0)
        elif self.pattern == "strides":  # the latest steps, or jumps back in strides
            close, far = age < self.near, age % self.near == 0
        else:
            close = far = (age < self.near * self.gap) & (age % self.gap == 0)
        first = (self.heads + 1) // 2
        seen = torch.stack([close] * first + [far] * (self.heads - first))
        found = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=seen & (age >= 0))
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  performer: `
class PerformerAttention(nn.Module):
    """Causal attention estimated from random measurements, with running totals (FAVOR+)."""

    def __init__(self, width, heads, features):
        super().__init__()
        self.heads, size = heads, width // heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        # Random directions at right angles to each other, with random lengths. They are never trained.
        turns = torch.cat([torch.linalg.qr(torch.randn(size, size))[0] for _ in range(0, features, size)])[:features]
        self.register_buffer("directions", turns * torch.randn(features, size).norm(dim=-1, keepdim=True))

    def measure(self, x):
        x = x / x.shape[-1] ** 0.25
        return x @ self.directions.T - x.square().sum(dim=-1, keepdim=True) / 2

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        q, k = self.measure(q).softmax(dim=-1), self.measure(k).exp()  # the scale of q cancels out below
        total = (k[..., None] * v[..., None, :]).cumsum(dim=2)
        found = torch.einsum("bhtf,bhtfs->bhts", q, total) / ((q * k.cumsum(dim=2)).sum(dim=-1, keepdim=True) + 1e-8)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  linformer: `
class LinformerAttention(nn.Module):
    """Every step looks at a few learned mixtures of all steps, before and after it."""

    def __init__(self, width, heads, steps, kept):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.squeeze_k, self.squeeze_v = nn.Linear(steps, kept, bias=False), nn.Linear(steps, kept, bias=False)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        k = self.squeeze_k(k.transpose(-1, -2)).transpose(-1, -2)
        v = self.squeeze_v(v.transpose(-1, -2)).transpose(-1, -2)
        found = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  primer: `
class PrimerAttention(nn.Module):
    """Causal attention whose queries, keys and values each blend three steps, as in Primer."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.blend = nn.Conv1d(3 * width, 3 * width, 3, groups=3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.blend(nn.functional.pad(self.qkv(self.norm(x)).transpose(1, 2), (2, 0))).transpose(1, 2)
        q, k, v = (t.reshape(batch, steps, self.heads, -1).transpose(1, 2) for t in x.chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  squared: `
class SquaredFeedForward(nn.Module):
    """A dense part that squares what ReLU lets through, as in Primer."""

    def __init__(self, width, inner):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.grow, self.shrink = nn.Linear(width, inner), nn.Linear(inner, width)

    def forward(self, x):
        return self.shrink(self.grow(self.norm(x)).relu().square())`,
  toward: `
def toward(x, goal, step):
    """Move from x a part of the way to the goal, staying at length 1."""
    return nn.functional.normalize(x + step * (nn.functional.normalize(goal, dim=-1) - x), dim=-1)`,
  sphere: `
class SphereAttention(nn.Module):
    """The attention half of an nGPT layer: vectors and weights all have length 1."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.start = heads, width**-0.5
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.sharp = nn.Parameter(torch.full((width,), self.start))
        self.step = nn.Parameter(torch.full((width,), self.start))

    def forward(self, x):
        batch, steps, width = x.shape
        x = nn.functional.normalize(x, dim=-1)
        looks = nn.functional.linear(x, nn.functional.normalize(self.qkv.weight, dim=1))
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in looks.chunk(3, dim=-1))
        sharp = (self.sharp / self.start).view(self.heads, 1, -1)
        q, k = (nn.functional.normalize(rotate(t), dim=-1) * sharp for t in (q, k))
        found = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=q.shape[-1] ** 0.5)
        found = found.transpose(1, 2).reshape(batch, steps, width)
        found = nn.functional.linear(found, nn.functional.normalize(self.out.weight, dim=0))
        return toward(x, found, (self.step * 0.05 / self.start).abs())  # starts with 5% of the way`,
  sphere_dense: `
class SphereFeedForward(nn.Module):
    """The dense half of an nGPT layer: vectors and weights all have length 1."""

    def __init__(self, width, inner):
        super().__init__()
        self.start = width**-0.5
        self.grow = nn.Linear(width, 2 * inner, bias=False)
        self.shrink = nn.Linear(inner, width, bias=False)
        self.scale = nn.Parameter(torch.ones(2 * inner))
        self.step = nn.Parameter(torch.full((width,), self.start))

    def forward(self, x):
        x = nn.functional.normalize(x, dim=-1)
        wide = nn.functional.linear(x, nn.functional.normalize(self.grow.weight, dim=1))
        a, b = (wide * self.scale * x.shape[-1] ** 0.5).chunk(2, dim=-1)
        found = nn.functional.linear(a * nn.functional.silu(b), nn.functional.normalize(self.shrink.weight, dim=0))
        return toward(x, found, (self.step * 0.05 / self.start).abs())  # starts with 5% of the way`,
  shared: `
class SharedEncoder(nn.Module):
    """One transformer layer, used several times with the same weights, as in ALBERT."""

    def __init__(self, width, rounds, heads, inner):
        super().__init__()
        self.rounds = rounds
        self.layer = nn.TransformerEncoderLayer(width, heads, inner, dropout=0.0, activation="gelu", batch_first=True)

    def forward(self, x):
        for _ in range(self.rounds):
            x = self.layer(x)
        return x`,
  attention_free: `
class AttentionFree(nn.Module):
    """An average of all earlier steps with learned scores for nearby places (AFT-local)."""

    def __init__(self, width, steps, window, size):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.here, self.there = nn.Parameter(torch.randn(steps, size) * 0.01), nn.Parameter(torch.randn(steps, size) * 0.01)
        self.register_buffer("past", torch.ones(steps, steps).tril())
        self.register_buffer("near", torch.ones(steps, steps).tril().triu(1 - window))

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        place = (self.here @ self.there.T * self.near).exp() * self.past  # further back, every place counts as 1
        loud = (k - k.amax(dim=1, keepdim=True)).exp()  # taking off the highest cancels out below
        return self.out(q.sigmoid() * (place @ (loud * v)) / (place @ loud + 1e-8))`,
};

export const ATTENTION_KERAS: Record<string, string> = {
  alibi: `
def alibi_attention(width, heads):
    """Causal attention that takes points off for distance instead of marking positions (ALiBi)."""
    whole = 2 ** (heads.bit_length() - 1)  # each head has its own slope, from steep to nearly flat
    slopes = [2 ** (-8 * (i + 1) / whole) for i in range(whole)] + [2 ** (-4 * (i + 1) / whole) for i in range(0, 2 * whole, 2)]

    def apply(x):
        steps, size = x.shape[1], width // heads
        x = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in ops.split(x, 3, axis=-1))
        age = np.arange(steps)[:, None] - np.arange(steps)
        penalty = np.where(age < 0, 1e9, np.array(slopes[:heads])[:, None, None] * age).astype("float32")  # later steps stay hidden
        found = ops.matmul(ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - penalty), v)
        return layers.Dense(width)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
  sparse: `
def sparse_attention(width, heads, pattern, near, gap=1):
    """Causal attention to a chosen few of the earlier steps: nearby ones, or one in every few."""

    def apply(x):
        steps, size = x.shape[1], width // heads
        x = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in ops.split(x, 3, axis=-1))
        age = np.arange(steps)[:, None] - np.arange(steps)
        if pattern == "blocks":  # its own block, or the last quarter of every block
            block = np.arange(steps) // near
            close, far = block[:, None] == block, (np.arange(steps) % near >= near - max(1, near // 4)) | (age == 0)
        elif pattern == "strides":  # the latest steps, or jumps back in strides
            close, far = age < near, age % near == 0
        else:
            close = far = (age < near * gap) & (age % gap == 0)
        first = (heads + 1) // 2
        seen = np.stack([close] * first + [far] * (heads - first))
        hidden = np.where(seen & (age >= 0), 0, 1e9).astype("float32")
        found = ops.matmul(ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - hidden), v)
        return layers.Dense(width)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
  performer: `
@keras.saving.register_keras_serializable()
class RandomMeasure(layers.Layer):
    """Compare each vector with random directions that are never trained."""

    def __init__(self, features, **kwargs):
        super().__init__(**kwargs)
        self.features = features

    def build(self, shape):
        count, size = self.features, shape[-1]
        # At right angles to each other, with random lengths.
        turns = np.concatenate([np.linalg.qr(np.random.randn(size, size))[0] for _ in range(0, count, size)])[:count]
        self.directions = self.add_weight(shape=(count, size), initializer="zeros", trainable=False)
        self.directions.assign(turns * np.linalg.norm(np.random.randn(count, size), axis=-1, keepdims=True))

    def call(self, x):
        x = x / x.shape[-1] ** 0.25
        return ops.matmul(x, ops.transpose(self.directions)) - ops.sum(ops.square(x), axis=-1, keepdims=True) / 2


def performer_attention(width, heads, features):
    """Causal attention estimated from random measurements, with running totals (FAVOR+)."""

    def apply(x):
        steps, measure = x.shape[1], RandomMeasure(features)
        x = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3)) for t in ops.split(x, 3, axis=-1))
        q, k = ops.softmax(measure(q)), ops.exp(measure(k))  # the scale of q cancels out below
        total = ops.cumsum(ops.expand_dims(k, -1) * ops.expand_dims(v, -2), axis=2)
        found = ops.einsum("bhtf,bhtfs->bhts", q, total) / (ops.sum(q * ops.cumsum(k, axis=2), axis=-1, keepdims=True) + 1e-8)
        return layers.Dense(width)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
  linformer: `
def linformer_attention(width, heads, steps, kept):
    """Every step looks at a few learned mixtures of all steps, before and after it."""
    size = width // heads

    def apply(x):
        x = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        q, k, v = (ops.reshape(t, (-1, steps, heads, size)) for t in ops.split(x, 3, axis=-1))
        k = layers.Dense(kept, use_bias=False)(ops.transpose(k, (0, 2, 3, 1)))  # heads, size, summaries
        v = layers.Dense(kept, use_bias=False)(ops.transpose(v, (0, 2, 3, 1)))
        scores = ops.softmax(ops.matmul(ops.transpose(q, (0, 2, 1, 3)), k) / size**0.5)
        found = ops.matmul(scores, ops.transpose(v, (0, 1, 3, 2)))
        return layers.Dense(width)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
  primer: `
def primer_attention(width, heads):
    """Causal attention whose queries, keys and values each blend three steps, as in Primer."""

    def apply(x):
        steps, size = x.shape[1], width // heads
        x = layers.Dense(3 * width, use_bias=False)(layers.LayerNormalization(epsilon=1e-5)(x))
        x = layers.DepthwiseConv1D(3, use_bias=False)(layers.ZeroPadding1D((2, 0))(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in ops.split(x, 3, axis=-1))
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
        return layers.Dense(width, use_bias=False)(ops.reshape(found, (-1, steps, width)))

    return apply`,
  squared: `
def squared_feed_forward(width, inner):
    """A dense part that squares what ReLU lets through, as in Primer."""

    def apply(x):
        x = layers.Dense(inner, activation="relu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Dense(width)(ops.square(x))

    return apply`,
  toward: `
def toward(x, goal, step):
    """Move from x a part of the way to the goal, staying at length 1."""
    return ops.normalize(x + step * (ops.normalize(goal, axis=-1) - x), axis=-1)`,
  sphere: `
@keras.saving.register_keras_serializable()
class SphereLook(layers.Layer):
    """The attention half of an nGPT layer: vectors and weights all have length 1."""

    def __init__(self, heads, **kwargs):
        super().__init__(**kwargs)
        self.heads = heads

    def build(self, shape):
        width = shape[-1]
        self.start = width**-0.5
        self.qkv = self.add_weight(shape=(width, 3 * width))
        self.out = self.add_weight(shape=(width, width))
        self.sharp = self.add_weight(shape=(width,), initializer=keras.initializers.Constant(self.start))
        self.step = self.add_weight(shape=(width,), initializer=keras.initializers.Constant(self.start))

    def call(self, x):
        steps, width = x.shape[1:]
        size = width // self.heads
        x = ops.normalize(x, axis=-1)
        looks = ops.split(ops.matmul(x, ops.normalize(self.qkv, axis=0)), 3, axis=-1)
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, self.heads, size)), (0, 2, 1, 3)) for t in looks)
        sharp = ops.reshape(self.sharp / self.start, (self.heads, 1, size))
        q, k = (ops.normalize(rotate(t), axis=-1) * sharp for t in (q, k))
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * size**0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        found = ops.reshape(ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3)), (-1, steps, width))
        found = ops.matmul(found, ops.normalize(self.out, axis=1))
        return toward(x, found, ops.abs(self.step * 0.05 / self.start))  # starts with 5% of the way


def sphere_attention(width, heads):
    return SphereLook(heads)`,
  sphere_dense: `
@keras.saving.register_keras_serializable()
class SphereDense(layers.Layer):
    """The dense half of an nGPT layer: vectors and weights all have length 1."""

    def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner

    def build(self, shape):
        width = shape[-1]
        self.start = width**-0.5
        self.grow = self.add_weight(shape=(width, 2 * self.inner))
        self.shrink = self.add_weight(shape=(self.inner, width))
        self.scale = self.add_weight(shape=(2 * self.inner,), initializer="ones")
        self.step = self.add_weight(shape=(width,), initializer=keras.initializers.Constant(self.start))

    def call(self, x):
        x = ops.normalize(x, axis=-1)
        wide = ops.matmul(x, ops.normalize(self.grow, axis=0)) * self.scale * x.shape[-1] ** 0.5
        a, b = ops.split(wide, 2, axis=-1)
        found = ops.matmul(a * ops.silu(b), ops.normalize(self.shrink, axis=1))
        return toward(x, found, ops.abs(self.step * 0.05 / self.start))  # starts with 5% of the way


def sphere_feed_forward(width, inner):
    return SphereDense(inner)`,
  shared: `
def shared_encoder(width, rounds, heads, inner):
    """One transformer layer, used several times with the same weights, as in ALBERT."""
    look = layers.MultiHeadAttention(heads, key_dim=width // heads)
    grow, shrink = layers.Dense(inner, activation="gelu"), layers.Dense(width)
    first, second = layers.LayerNormalization(epsilon=1e-5), layers.LayerNormalization(epsilon=1e-5)

    def apply(x):
        for _ in range(rounds):
            x = first(x + look(x, x))
            x = second(x + shrink(grow(x)))
        return x

    return apply`,
  attention_free: `
@keras.saving.register_keras_serializable()
class PlaceAverage(layers.Layer):
    """An average of all earlier steps, by how loud they are and where they stand."""

    def __init__(self, window, size, **kwargs):
        super().__init__(**kwargs)
        self.window, self.size = window, size

    def build(self, k_shape, v_shape):
        start = keras.initializers.RandomNormal(stddev=0.01)
        self.here = self.add_weight(shape=(k_shape[1], self.size), initializer=start)
        self.there = self.add_weight(shape=(k_shape[1], self.size), initializer=keras.initializers.RandomNormal(stddev=0.01))

    def call(self, k, v):
        past = np.tril(np.ones((k.shape[1], k.shape[1]), "float32"))
        near = np.triu(past, 1 - self.window)
        place = ops.exp(ops.matmul(self.here, ops.transpose(self.there)) * near) * past  # further back, every place counts as 1
        loud = ops.exp(k - ops.max(k, axis=1, keepdims=True))  # taking off the highest cancels out below
        return ops.matmul(place, loud * v) / (ops.matmul(place, loud) + 1e-8)


def attention_free(width, steps, window, size):
    """An average of all earlier steps with learned scores for nearby places (AFT-local)."""

    def apply(x):
        q, k, v = ops.split(layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x)), 3, axis=-1)
        return layers.Dense(width)(ops.sigmoid(q) * PlaceAverage(window, size)(k, v))

    return apply`,
};
