/** Python for the blocks in science.ts. */
export const SCIENCE_TORCH: Record<string, string> = {
  fourier_operator: `
class FourierOperator(nn.Module):
    """Mix the channels of the slowest waves, and add 1x1 filters, as in the Fourier Neural Operator."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        # one matrix per wave; the last 2 are the real and imaginary part
        self.weight = nn.Parameter(torch.rand(width, width, 2 * modes, modes, 2) / width**2)
        self.local = nn.Conv2d(width, width, 1)

    def forward(self, x):
        m, waves = self.modes, torch.fft.rfft2(x)
        slow = torch.cat([waves[:, :, :m, :m], waves[:, :, -m:, :m]], dim=2)
        slow = torch.einsum("bihw,iohw->bohw", slow, torch.view_as_complex(self.weight))
        kept = torch.zeros_like(waves)
        kept[:, :, :m, :m], kept[:, :, -m:, :m] = slow[:, :, :m], slow[:, :, m:]
        return nn.functional.gelu(torch.fft.irfft2(kept, s=x.shape[2:]) + self.local(x))`,
  slice_attention: `
class SliceAttention(nn.Module):
    """Sort the spots into groups, let the groups look at each other, and hand the result back, as in Transolver."""

    def __init__(self, width, heads, slices, ratio):
        super().__init__()
        self.heads, size = heads, width // heads
        self.norm = nn.LayerNorm(width)
        self.look, self.value = nn.Conv2d(width, width, 3, padding=1), nn.Conv2d(width, width, 3, padding=1)
        self.sort, self.softness = nn.Linear(size, slices), nn.Parameter(torch.full((heads, 1, 1), 0.5))
        nn.init.orthogonal_(self.sort.weight)
        self.q, self.k, self.v = (nn.Linear(size, size, bias=False) for _ in range(3))
        self.out = nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width))

    def split(self, x):  # to heads, spots, size
        return x.flatten(2).unflatten(1, (self.heads, -1)).transpose(2, 3)

    def forward(self, x):
        spots = x.flatten(2).transpose(1, 2)
        y = self.norm(spots).transpose(1, 2).reshape(x.shape)
        share = (self.sort(self.split(self.look(y))) / self.softness.clamp(0.1, 5)).softmax(-1)  # how much each spot belongs to each group
        groups = share.transpose(2, 3) @ self.split(self.value(y)) / (share.sum(2).unsqueeze(-1) + 1e-5)
        groups = nn.functional.scaled_dot_product_attention(self.q(groups), self.k(groups), self.v(groups))
        spots = spots + self.out((share @ groups).transpose(1, 2).flatten(2))
        return (spots + self.dense(spots)).transpose(1, 2).reshape(x.shape)`,
  vision_graph: `
def graph_mix(inputs, outputs, groups=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 1, groups=groups), nn.BatchNorm2d(outputs))


class VisionGraphBlock(nn.Module):
    """Link every spot to the most similar ones and read what stands out there, as in Vision GNN."""

    def __init__(self, width, neighbors, gap, ratio):
        super().__init__()
        self.neighbors, self.gap = neighbors, gap
        self.start = graph_mix(width, width)
        self.read = nn.Sequential(graph_mix(2 * width, 2 * width, groups=4), nn.GELU(), graph_mix(2 * width, width))
        self.dense = nn.Sequential(graph_mix(width, ratio * width), nn.GELU(), graph_mix(ratio * width, width))

    def forward(self, x):
        spots = self.start(x).flatten(2).transpose(1, 2)
        unit = nn.functional.normalize(spots.detach(), dim=-1)
        near = (unit @ unit.transpose(1, 2)).topk(self.neighbors * self.gap).indices[:, :, :: self.gap]
        others = spots.gather(1, near.flatten(1).unsqueeze(-1).expand(-1, -1, x.shape[1])).unflatten(1, near.shape[1:])
        most = (others - spots.unsqueeze(2)).amax(2)  # the largest difference to any neighbor
        both = torch.stack([spots, most], dim=-1).flatten(2)
        x = x + self.read(both.transpose(1, 2).unflatten(2, x.shape[2:]))
        return x + self.dense(x)`,
  picture_points: `
class PicturePoints(nn.Module):
    """Turn a picture into a set: the place and color of its brightest pixels."""

    def __init__(self, count):
        super().__init__()
        self.count = count

    def forward(self, x):
        colors, (height, width) = x.flatten(2).transpose(1, 2), x.shape[2:]
        down, across = torch.meshgrid(torch.linspace(-1, 1, height, device=x.device), torch.linspace(-1, 1, width, device=x.device), indexing="ij")
        places = torch.stack([across, down], dim=-1).flatten(0, 1)
        pick = colors.mean(-1).topk(self.count).indices
        return torch.cat([places[pick], colors.gather(1, pick.unsqueeze(-1).expand(-1, -1, x.shape[1]))], dim=-1)`,
  set_look: `
class SetLook(nn.Module):
    """One set reads another: attention, then a small dense part, as in the Set Transformer."""

    def __init__(self, inputs, source, width, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = nn.Linear(inputs, width), nn.Linear(source, width), nn.Linear(source, width)
        self.dense, self.norm1, self.norm2 = nn.Linear(width, width), nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, x, source):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (self.q(x), self.k(source), self.v(source)))
        share = (q @ k.transpose(2, 3) / (self.heads * q.shape[-1]) ** 0.5).softmax(-1)
        y = self.norm1((q + share @ v).transpose(1, 2).flatten(2))
        return self.norm2(y + torch.relu(self.dense(y)))`,
  induced_set: `
class InducedSetAttention(nn.Module):
    """A few learned vectors read the set, then every point reads them (ISAB)."""

    def __init__(self, inputs, width, heads, inducing):
        super().__init__()
        self.start = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, inducing, width)))
        self.collect, self.share = SetLook(width, inputs, width, heads), SetLook(inputs, width, width, heads)

    def forward(self, x):
        return self.share(x, self.collect(self.start.expand(x.shape[0], -1, -1), x))`,
  set_pool: `
class AttentionSetPool(nn.Module):
    """Learned questions read the whole set, and only their answers are kept (PMA)."""

    def __init__(self, width, seeds, heads):
        super().__init__()
        self.start = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, seeds, width)))
        self.read = SetLook(width, width, width, heads)

    def forward(self, x):
        return self.read(self.start.expand(x.shape[0], -1, -1), x)`,
};

export const SCIENCE_KERAS: Record<string, string> = {
  fourier_operator: `
@keras.saving.register_keras_serializable()
class SlowWaves(layers.Layer):
    """Take maps apart into their slowest waves, mix the channels of each wave, and put the maps back together."""

    def __init__(self, modes, **kwargs):
        super().__init__(**kwargs)
        self.modes = modes

    def build(self, shape):
        width, start = shape[-1], keras.initializers.RandomUniform(0, 1 / shape[-1] ** 2)
        self.real = self.add_weight(shape=(2 * self.modes, self.modes, width, width), initializer=start, name="real")
        self.imaginary = self.add_weight(shape=(2 * self.modes, self.modes, width, width), initializer=start, name="imaginary")

    def call(self, x):
        height, width, m = x.shape[1], x.shape[2], self.modes

        def waves(speeds, size, sign, scale=1.0):  # cosine and sine: one row per wave, one column per place
            turn = 2 * np.pi * np.outer(speeds, np.arange(size)) / size
            return (np.cos(turn) * scale).astype("float32"), (sign * np.sin(turn) * scale).astype("float32")

        def times(rule, a, b):  # complex numbers as pairs
            return ops.einsum(rule, a[0], b[0]) - ops.einsum(rule, a[1], b[1]), ops.einsum(rule, a[0], b[1]) + ops.einsum(rule, a[1], b[0])

        tall, wide = np.concatenate([np.arange(m), np.arange(-m, 0)]), np.arange(m)
        twice = np.where(wide > 0, 2, 1)[:, None] / (height * width)  # each wave stands for its mirror image too
        slow = times("bhwc,kw->bhkc", (x, ops.zeros_like(x)), waves(wide, width, -1))
        slow = times("bhkc,fh->bfkc", slow, waves(tall, height, -1))
        slow = times("bfkc,fkco->bfko", slow, (self.real, self.imaginary))
        rows = times("bfko,fh->bhko", slow, waves(tall, height, 1))
        cosine, sine = waves(wide, width, 1, twice)
        return ops.einsum("bhko,kw->bhwo", rows[0], cosine) - ops.einsum("bhko,kw->bhwo", rows[1], sine)

    def get_config(self):
        return {**super().get_config(), "modes": self.modes}


def fourier_operator(modes):
    """Mix the channels of the slowest waves, and add 1x1 filters, as in the Fourier Neural Operator."""
    return lambda x: ops.gelu(SlowWaves(modes)(x) + layers.Conv2D(x.shape[-1], 1)(x), approximate=False)`,
  slice_attention: `
@keras.saving.register_keras_serializable()
class SliceShare(layers.Layer):
    """Turn scores into shares of each group. Every head learns how sharp its groups are."""

    def build(self, shape):
        self.softness = self.add_weight(shape=(shape[1], 1, 1), initializer=keras.initializers.Constant(0.5), name="softness")

    def call(self, scores):
        return ops.softmax(scores / ops.clip(self.softness, 0.1, 5.0), axis=-1)


def slice_attention(heads, slices, ratio):
    """Sort the spots into groups, let the groups look at each other, and hand the result back, as in Transolver."""

    def apply(x):
        height, width, channels = x.shape[1:]
        spots, size = height * width, channels // heads

        def split(t):  # to heads, spots, size
            return ops.transpose(ops.reshape(t, (-1, spots, heads, size)), (0, 2, 1, 3))

        y = layers.LayerNormalization(epsilon=1e-5)(x)
        look, value = split(layers.Conv2D(channels, 3, padding="same")(y)), split(layers.Conv2D(channels, 3, padding="same")(y))
        share = SliceShare()(layers.Dense(slices, kernel_initializer="orthogonal")(look))  # how much each spot belongs to each group
        total = ops.expand_dims(ops.sum(share, axis=2), -1)
        groups = ops.matmul(ops.transpose(share, (0, 1, 3, 2)), value) / (total + 1e-5)
        q, k, v = (layers.Dense(size, use_bias=False)(groups) for _ in range(3))
        groups = ops.matmul(ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5), v)
        back = ops.reshape(ops.transpose(ops.matmul(share, groups), (0, 2, 1, 3)), (-1, height, width, channels))
        x = x + layers.Dense(channels)(back)
        y = layers.Dense(ratio * channels)(layers.LayerNormalization(epsilon=1e-5)(x))
        return x + layers.Dense(channels)(ops.gelu(y, approximate=False))

    return apply`,
  vision_graph: `
def vision_graph_block(neighbors, gap, ratio):
    """Link every spot to the most similar ones and read what stands out there, as in Vision GNN."""

    def mix(x, outputs, groups=1):
        return layers.BatchNormalization()(layers.Conv2D(outputs, 1, groups=groups)(x))

    def apply(x):
        height, width, channels = x.shape[1:]
        spots = ops.reshape(mix(x, channels), (-1, height * width, channels))
        fixed = ops.stop_gradient(spots)
        unit = fixed / (ops.sqrt(ops.sum(ops.square(fixed), axis=-1, keepdims=True)) + 1e-6)
        near = ops.top_k(ops.matmul(unit, ops.transpose(unit, (0, 2, 1))), neighbors * gap)[1][:, :, ::gap]
        near = ops.repeat(ops.reshape(near, (-1, height * width * neighbors, 1)), channels, axis=-1)
        others = ops.reshape(ops.take_along_axis(spots, near, axis=1), (-1, height * width, neighbors, channels))
        most = ops.max(others - ops.expand_dims(spots, 2), axis=2)  # the largest difference to any neighbor
        both = ops.reshape(ops.stack([spots, most], axis=-1), (-1, height, width, 2 * channels))
        x = x + mix(ops.gelu(mix(both, 2 * channels, groups=4), approximate=False), channels)
        return x + mix(ops.gelu(mix(x, ratio * channels), approximate=False), channels)

    return apply`,
  picture_points: `
def picture_points(count):
    """Turn a picture into a set: the place and color of its brightest pixels."""

    def apply(x):
        height, width, channels = x.shape[1:]
        colors = ops.reshape(x, (-1, height * width, channels))
        across, down = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
        places = np.stack([across, down], axis=-1).reshape(1, height * width, 2).astype("float32")
        table = ops.concatenate([ops.zeros_like(colors[:, :, :1]) + places, colors], axis=-1)
        pick = ops.top_k(ops.mean(colors, axis=-1), count)[1]
        return ops.take_along_axis(table, ops.repeat(ops.expand_dims(pick, -1), channels + 2, axis=-1), axis=1)

    return apply`,
  set_look: `
@keras.saving.register_keras_serializable()
class SetStart(layers.Layer):
    """A few learned vectors, the same for every set."""

    def __init__(self, count, width, **kwargs):
        super().__init__(**kwargs)
        self.count, self.width = count, width

    def build(self, shape):
        self.start = self.add_weight(shape=(self.count, self.width), initializer="glorot_uniform", name="start")

    def call(self, x):
        return ops.zeros_like(x[:, :1, :1]) + self.start

    def get_config(self):
        return {**super().get_config(), "count": self.count, "width": self.width}


def set_look(x, source, width, heads):
    """One set reads another: attention, then a small dense part, as in the Set Transformer."""
    q, k, v = layers.Dense(width)(x), layers.Dense(width)(source), layers.Dense(width)(source)
    q, k, v = (ops.transpose(ops.reshape(t, (-1, t.shape[1], heads, width // heads)), (0, 2, 1, 3)) for t in (q, k, v))
    share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / width**0.5)
    y = ops.reshape(ops.transpose(q + ops.matmul(share, v), (0, 2, 1, 3)), (-1, x.shape[1], width))
    y = layers.LayerNormalization(epsilon=1e-5)(y)
    return layers.LayerNormalization(epsilon=1e-5)(y + layers.Dense(width, activation="relu")(y))`,
  induced_set: `
def induced_set_attention(width, heads, inducing):
    """A few learned vectors read the set, then every point reads them (ISAB)."""
    return lambda x: set_look(x, set_look(SetStart(inducing, width)(x), x, width, heads), width, heads)`,
  set_pool: `
def attention_set_pool(seeds, heads):
    """Learned questions read the whole set, and only their answers are kept (PMA)."""
    return lambda x: set_look(SetStart(seeds, x.shape[-1])(x), x, x.shape[-1], heads)`,
};
