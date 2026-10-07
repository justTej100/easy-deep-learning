/** Python for the blocks in generate.ts. */
export const GENERATE_TORCH: Record<string, string> = {
  variational_sample: `
class PullToCenter(torch.autograd.Function):
    """Passes x on unchanged and adds a second loss to the training."""

    @staticmethod
    def forward(ctx, x, loss):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, change):
        return change, change.new_ones(())


class VariationalSample(nn.Module):
    """A middle and a spread for every number; training continues with a random point in between (VAE)."""

    def __init__(self, inputs, size, pull):
        super().__init__()
        self.pull, self.both = pull, nn.Linear(inputs, 2 * size)

    def forward(self, x):
        middle, spread = self.both(x.movedim(1, -1)).chunk(2, dim=-1)
        if self.training:
            spread = spread.clamp(-10, 10)  # the logarithm of the variance
            apart = 0.5 * (middle**2 + spread.exp() - 1 - spread).flatten(1).sum(dim=1)  # KL distance to the standard normal
            middle = PullToCenter.apply(middle, self.pull * apart.mean())
            middle = middle + torch.randn_like(middle) * (0.5 * spread).exp()
        return middle.movedim(-1, 1)`,
  finite_scalar: `
class FiniteScalar(nn.Module):
    """Round every channel to one of a few values; together they are the code (FSQ)."""

    def __init__(self, levels):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32).view(-1, 1, 1), persistent=False)

    def forward(self, x):
        reach = (self.levels - 1) * (1 - 1e-3) / 2
        offset = 0.5 * (self.levels % 2 == 0)  # an even number of values has no middle one
        x = torch.tanh(x + torch.tan(offset / reach)) * reach - offset
        x = x + (x.round() - x).detach()  # rounding has no slope, so the training signal skips it
        return x / (self.levels // 2)`,
  tile_layer: `
class TileLayer(nn.Module):
    """Every tile looks at every tile, then a dense part. The norms come first, as in ViT."""

    def __init__(self, width, heads, inner, bias=True):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=bias), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.dense(self.norm2(x))`,
  masked_encoder: `
class MaskedEncoder(nn.Module):
    """Read a few random tiles and put a learned stand-in where the others were, as in MAE."""

    def __init__(self, width, size, depth, heads, inner, hide):
        super().__init__()
        self.hide = hide
        self.steps = nn.Sequential(*(TileLayer(width, heads, inner) for _ in range(depth)), nn.LayerNorm(width, eps=1e-6), nn.Linear(width, size))
        self.missing = nn.Parameter(torch.randn(size) * 0.02)

    def forward(self, x):
        batch, tiles, width = x.shape
        if not self.training:
            return self.steps(x)
        keep = max(1, int(tiles * (1 - self.hide)))
        chosen = torch.rand(batch, tiles, device=x.device).argsort(dim=1)[:, :keep, None]
        seen = self.steps(x.gather(1, chosen.expand(-1, -1, width)))  # the hidden tiles cost nothing
        everything = self.missing.to(seen.dtype).expand(batch, tiles, -1)
        return everything.scatter(1, chosen.expand_as(seen), seen)`,
  long_skip: `
class LongSkipTransformer(nn.Module):
    """Early layers hand what they saw to late layers, like a U-Net made of tiles (U-ViT)."""

    def __init__(self, width, depth, heads, inner, far=True):
        super().__init__()
        self.layers = nn.ModuleList(TileLayer(width, heads, inner, bias=not far) for _ in range(depth))
        self.joins = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(depth // 2 if far else 0))

    def forward(self, x):
        half, kept = len(self.joins), []
        for i, layer in enumerate(self.layers):
            if half and i > half:
                x = self.joins[i - half - 1](torch.cat([x, kept.pop()], dim=-1))
            x = layer(x)
            if i < half:
                kept.append(x)
        return x`,
  diffusion_block: `
def zero_filter(inputs, outputs, kernel):
    """A filter that starts at zero, so its block changes nothing at first."""
    conv = nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class SpotLook(nn.Module):
    """Every spot of the picture looks at every other one."""

    def __init__(self, width, groups):
        super().__init__()
        self.norm, self.qkv, self.out = nn.GroupNorm(groups, width, eps=1e-6), nn.Conv2d(width, 3 * width, 1), zero_filter(width, width, 1)

    def forward(self, x):
        q, k, v = (t.flatten(2).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=1))
        return x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape))


class DiffusionBlock(nn.Module):
    """Two filters with group norms and a skip connection, then attention if wanted, as in DDPM."""

    def __init__(self, inputs, outputs, groups, look=False):
        super().__init__()
        self.steps = nn.Sequential(
            nn.GroupNorm(groups, inputs, eps=1e-6), nn.SiLU(), nn.Conv2d(inputs, outputs, 3, padding=1),
            nn.GroupNorm(groups, outputs, eps=1e-6), nn.SiLU(), zero_filter(outputs, outputs, 3),
        )
        self.match = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)
        self.look = SpotLook(outputs, groups) if look else nn.Identity()

    def forward(self, x):
        return self.look(self.match(x) + self.steps(x))`,
};

export const GENERATE_KERAS: Record<string, string> = {
  variational_sample: `
@keras.saving.register_keras_serializable()
class VariationalSample(layers.Layer):
    """A middle and a spread for every number; training continues with a random point in between (VAE)."""

    def __init__(self, size, pull, **kwargs):
        super().__init__(**kwargs)
        self.size, self.pull = size, pull
        self.both = layers.Dense(2 * size)
        self.seed = keras.random.SeedGenerator()

    def build(self, shape):
        self.both.build(shape)

    def call(self, x, training=None):
        middle, spread = ops.split(self.both(x), 2, axis=-1)
        if not training:
            return middle
        spread = ops.clip(spread, -10, 10)  # the logarithm of the variance
        apart = 0.5 * (ops.square(middle) + ops.exp(spread) - 1 - spread)  # KL distance to the standard normal
        self.add_loss(self.pull * ops.mean(ops.sum(ops.reshape(apart, (-1, int(np.prod(x.shape[1:-1])) * self.size)), axis=-1)))
        return middle + keras.random.normal(ops.shape(middle), seed=self.seed) * ops.exp(0.5 * spread)

    def get_config(self):
        return {**super().get_config(), "size": self.size, "pull": self.pull}`,
  finite_scalar: `
def finite_scalar(levels):
    """Round every channel to one of a few values; together they are the code (FSQ)."""
    levels = np.array(levels, dtype="float32")
    reach = (levels - 1) * (1 - 1e-3) / 2
    offset = 0.5 * (levels % 2 == 0)  # an even number of values has no middle one
    reach, offset, shift = (t.astype("float32") for t in (reach, offset, np.tan(offset / reach)))

    def apply(x):
        x = ops.tanh(x + shift) * reach - offset
        x = x + ops.stop_gradient(ops.round(x) - x)  # rounding has no slope, so the training signal skips it
        return x / (levels // 2)

    return apply`,
  tile_layer: `
def tile_layer(x, heads, inner, bias=True, seen=None):
    """Every tile looks at every tile that is not hidden, then a dense part. The norms come first, as in ViT."""
    _, tiles, width = x.shape
    parts = ops.split(layers.Dense(3 * width, use_bias=bias)(layers.LayerNormalization(epsilon=1e-6)(x)), 3, axis=-1)
    q, k, v = (ops.transpose(ops.reshape(t, (-1, tiles, heads, width // heads)), (0, 2, 1, 3)) for t in parts)
    scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / (width // heads) ** 0.5
    if seen is not None:
        scores = scores - 1e9 * (1 - ops.reshape(seen, (-1, 1, 1, tiles)))
    found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
    x = x + layers.Dense(width)(ops.reshape(found, (-1, tiles, width)))
    y = layers.Dense(inner)(layers.LayerNormalization(epsilon=1e-6)(x))
    return x + layers.Dense(width)(ops.gelu(y, approximate=False))`,
  masked_encoder: `
@keras.saving.register_keras_serializable()
class ChooseTiles(layers.Layer):
    """1 for tiles the network may see, 0 for hidden ones. Outside training nothing is hidden."""

    def __init__(self, hide, **kwargs):
        super().__init__(**kwargs)
        self.hide = hide
        self.seed = keras.random.SeedGenerator()

    def call(self, x, training=None):
        if not training:
            return ops.ones_like(x[..., 0])
        tiles = x.shape[1]
        keep = max(1, int(tiles * (1 - self.hide)))
        order = ops.argsort(ops.argsort(keras.random.uniform((ops.shape(x)[0], tiles), seed=self.seed), axis=-1), axis=-1)
        return ops.cast(order < keep, x.dtype)

    def get_config(self):
        return {**super().get_config(), "hide": self.hide}


@keras.saving.register_keras_serializable()
class StandIn(layers.Layer):
    """Put the same learned vector in the place of every hidden tile."""

    def build(self, x_shape, seen_shape):
        self.missing = self.add_weight(shape=(x_shape[-1],), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x, seen):
        seen = ops.expand_dims(seen, -1)
        return x * seen + self.missing * (1 - seen)


def masked_encoder(size, depth, heads, inner, hide):
    """Read a few random tiles and put a learned stand-in where the others were, as in MAE."""

    def apply(x):
        seen = ChooseTiles(hide)(x)
        for _ in range(depth):
            x = tile_layer(x, heads, inner, seen=seen)
        return StandIn()(layers.Dense(size)(layers.LayerNormalization(epsilon=1e-6)(x)), seen)

    return apply`,
  long_skip: `
def long_skip_transformer(depth, heads, inner, far=True):
    """Early layers hand what they saw to late layers, like a U-Net made of tiles (U-ViT)."""

    def apply(x):
        half, kept = depth // 2 if far else 0, []
        for i in range(depth):
            if half and i > half:
                x = layers.Dense(x.shape[-1])(ops.concatenate([x, kept.pop()], axis=-1))
            x = tile_layer(x, heads, inner, bias=not far)
            if i < half:
                kept.append(x)
        return x

    return apply`,
  diffusion_block: `
def diffusion_block(outputs, groups, look=False):
    """Two filters with group norms and a skip connection, then attention if wanted, as in DDPM."""

    def norm(x):
        return layers.GroupNormalization(groups, epsilon=1e-6)(x)

    def spots(x):  # every spot of the picture looks at every other one
        _, high, wide, width = x.shape
        q, k, v = (ops.reshape(t, (-1, high * wide, width)) for t in ops.split(layers.Dense(3 * width)(norm(x)), 3, axis=-1))
        share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 2, 1))) / width**0.5)
        found = ops.reshape(ops.matmul(share, v), (-1, high, wide, width))
        return x + layers.Dense(width, kernel_initializer="zeros")(found)

    def apply(x):
        y = layers.Conv2D(outputs, 3, padding="same")(ops.silu(norm(x)))
        y = layers.Conv2D(outputs, 3, padding="same", kernel_initializer="zeros")(ops.silu(norm(y)))  # changes nothing at first
        x = y + (x if x.shape[-1] == outputs else layers.Conv2D(outputs, 1)(x))
        return spots(x) if look else x

    return apply`,
};
