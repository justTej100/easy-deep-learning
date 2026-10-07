/** Python for the blocks in hybrids.ts. */
export const HYBRIDS_TORCH: Record<string, string> = {
  bot_block: `
class SpotAttention(nn.Module):
    """Every spot looks at every other, and knows how many rows and columns lie between them."""

    def __init__(self, width, high, wide, heads):
        super().__init__()
        size = width // heads
        self.heads = heads
        self.ask = nn.Conv2d(width, 3 * width, 1, bias=False)
        self.rows = nn.Parameter(torch.randn(2 * high - 1, size) * size**-0.5)
        self.columns = nn.Parameter(torch.randn(2 * wide - 1, size) * size**-0.5)

    def forward(self, x):
        high, wide = x.shape[2:]
        q, k, v = self.ask(x).view(len(x), 3, self.heads, -1, high * wide).unbind(1)
        down, right = torch.arange(high, device=x.device), torch.arange(wide, device=x.device)
        rows = self.rows[down - down[:, None] + high - 1]  # one vector for every distance
        columns = self.columns[right - right[:, None] + wide - 1]
        spots = q.unflatten(3, (high, wide))
        place = torch.einsum("bhdyx,yjd->bhyxj", spots, rows)[..., None] + torch.einsum("bhdyx,xjd->bhyxj", spots, columns)[..., None, :]
        match = q.transpose(2, 3) @ k + place.flatten(4).flatten(2, 3)
        match = torch.softmax(match / q.shape[2] ** 0.5, dim=-1)
        return (v @ match.transpose(2, 3)).reshape(x.shape)


class BoTBlock(nn.Module):
    """A ResNet bottleneck with attention in place of the 3x3 filter, as in BoTNet."""

    def __init__(self, inputs, high, wide, outputs, stride, heads):
        super().__init__()
        small = max(1, outputs // 4)
        self.steps = nn.Sequential(
            conv_norm(inputs, small), nn.ReLU(),
            SpotAttention(small, high, wide, heads), nn.AvgPool2d(stride, ceil_mode=True), nn.BatchNorm2d(small), nn.ReLU(),
            conv_norm(small, outputs),
        )
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        return torch.relu(self.steps(x) + self.shortcut(x))`,
  conv_tokenizer: `
class ConvTokenizer(nn.Module):
    """Overlapping filters turn a picture into a sequence, as in the Compact Convolutional Transformer."""

    def __init__(self, channels, width, layers, kernel, inner):
        super().__init__()
        sizes = [channels] + [inner] * (layers - 1) + [width]
        steps = []
        for i, o in zip(sizes, sizes[1:]):
            steps += [nn.Conv2d(i, o, kernel, max(1, kernel // 2 - 1), kernel // 2, bias=False), nn.ReLU(), nn.MaxPool2d(3, 2, padding=1)]
        self.steps = nn.Sequential(*steps)

    def forward(self, x):
        return self.steps(x).flatten(2).transpose(1, 2)  # one row per spot`,
  sequence_pool: `
class SequencePool(nn.Module):
    """Score every step, then add them up by score."""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1)

    def forward(self, x):
        return (self.score(x).softmax(dim=1) * x).sum(dim=1)`,
  multi_scale_linear: `
class MultiScaleLinearAttention(nn.Module):
    """Attention with ReLU instead of softmax, at two sizes. No spot is compared with another one directly."""

    def __init__(self, width, heads, near):
        super().__init__()
        self.heads = heads
        self.ask = nn.Conv2d(width, 3 * width, 1, bias=False)
        self.gather = nn.Sequential(  # the same questions, keys and values, seen over a larger area
            nn.Conv2d(3 * width, 3 * width, near, padding=near // 2, groups=3 * width, bias=False),
            nn.Conv2d(3 * width, 3 * width, 1, groups=3 * heads, bias=False),
        )
        self.out = conv_norm(2 * width, width)

    def forward(self, x):
        batch, width, high, wide = x.shape
        y = self.ask(x)
        y = torch.cat([y, self.gather(y)], dim=1).view(batch, 2 * self.heads, -1, high * wide)
        q, k, v = y.chunk(3, dim=2)
        q, k = torch.relu(q), torch.relu(k)
        summary = v @ k.transpose(2, 3)  # its size does not depend on the picture
        share = k.sum(dim=3, keepdim=True).transpose(2, 3) @ q
        return self.out((summary @ q / (share + 1e-6)).reshape(batch, 2 * width, high, wide))


class MultiScaleLinearBlock(nn.Module):
    """Linear attention at two sizes, then a dense part with a small filter, as in EfficientViT."""

    def __init__(self, width, heads, near, ratio):
        super().__init__()
        wide = width * ratio
        self.look = MultiScaleLinearAttention(width, heads, near)
        self.dense = nn.Sequential(
            nn.Conv2d(width, wide, 1), nn.Hardswish(), nn.Conv2d(wide, wide, 3, padding=1, groups=wide), nn.Hardswish(), conv_norm(wide, width)
        )

    def forward(self, x):
        x = x + self.look(x)
        return x + self.dense(x)`,
  uniformer_near: `
class UniFormerNear(nn.Module):
    """Learns from the surroundings with a 5x5 filter, as in the first stages of UniFormer."""

    def __init__(self, width, ratio):
        super().__init__()
        self.place = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.look = nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, width, 1), nn.Conv2d(width, width, 5, padding=2, groups=width), nn.Conv2d(width, width, 1))
        self.dense = nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, ratio * width, 1), nn.GELU(), nn.Conv2d(ratio * width, width, 1))

    def forward(self, x):
        x = x + self.place(x)
        x = x + self.look(x)
        return x + self.dense(x)`,
  uniformer_far: `
class UniFormerFar(nn.Module):
    """Every spot looks at every other, as in the last stages of UniFormer."""

    def __init__(self, width, heads, ratio):
        super().__init__()
        self.heads = heads
        self.place = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm, self.ask, self.out = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width))

    def forward(self, x):
        shape = x.shape
        x = (x + self.place(x)).flatten(2).transpose(1, 2)
        q, k, v = self.ask(self.norm(x)).unflatten(2, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        x = x + self.dense(x)
        return x.transpose(1, 2).reshape(shape)`,
};

export const HYBRIDS_KERAS: Record<string, string> = {
  bot_block: `
@keras.saving.register_keras_serializable()
class SpotDistance(layers.Layer):
    """Scores for how many rows and columns lie between two spots."""

    def build(self, shape):
        _, high, wide, _, size = shape
        start = keras.initializers.RandomNormal(stddev=size**-0.5)
        self.rows = self.add_weight(shape=(2 * high - 1, size), initializer=start)
        self.columns = self.add_weight(shape=(2 * wide - 1, size), initializer=keras.initializers.RandomNormal(stddev=size**-0.5))

    def call(self, q):
        _, high, wide, heads, _ = q.shape
        down, right = np.arange(high), np.arange(wide)
        rows = ops.take(self.rows, down - down[:, None] + high - 1, axis=0)  # one vector for every distance
        columns = ops.take(self.columns, right - right[:, None] + wide - 1, axis=0)
        place = ops.einsum("byxhd,yjd->bhyxj", q, rows)[..., None] + ops.einsum("byxhd,xjd->bhyxj", q, columns)[..., None, :]
        return ops.reshape(place, (-1, heads, high * wide, high * wide))

    def compute_output_shape(self, shape):
        return (shape[0], shape[3], shape[1] * shape[2], shape[1] * shape[2])


def spot_attention(heads):
    """Every spot looks at every other, and knows how many rows and columns lie between them."""

    def apply(x):
        _, high, wide, width = x.shape
        size = width // heads
        q, k, v = (layers.Reshape((high * wide, heads, size))(y) for y in ops.split(layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1))
        place = SpotDistance()(layers.Reshape((high, wide, heads, size))(q))
        match = ops.softmax((ops.einsum("bihd,bjhd->bhij", q, k) + place) / size**0.5, axis=-1)
        return layers.Reshape((high, wide, width))(ops.einsum("bhij,bjhd->bihd", match, v))

    return apply


def bot_block(outputs, stride, heads):
    """A ResNet bottleneck with attention in place of the 3x3 filter, as in BoTNet."""

    def apply(x):
        y = spot_attention(heads)(conv_norm(max(1, outputs // 4), act="relu")(x))
        y = layers.AveragePooling2D(stride, padding="same")(y) if stride > 1 else y
        y = conv_norm(outputs)(layers.Activation("relu")(layers.BatchNormalization()(y)))
        same = stride == 1 and x.shape[-1] == outputs
        return layers.Activation("relu")(y + (x if same else conv_norm(outputs, 1, stride)(x)))

    return apply`,
  conv_tokenizer: `
def conv_tokenizer(width, depth, kernel, inner):
    """Overlapping filters turn a picture into a sequence, as in the Compact Convolutional Transformer."""

    def apply(x):
        for size in [inner] * (depth - 1) + [width]:
            x = layers.Conv2D(size, kernel, strides=max(1, kernel // 2 - 1), padding="same", use_bias=False, activation="relu")(x)
            x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
        return layers.Reshape((-1, width))(x)  # one row per spot

    return apply`,
  sequence_pool: `
def sequence_pool():
    """Score every step, then add them up by score."""

    def apply(x):
        return ops.sum(ops.softmax(layers.Dense(1)(x), axis=1) * x, axis=1)

    return apply`,
  multi_scale_linear: `
def multi_scale_linear_attention(heads, near):
    """Attention with ReLU instead of softmax, at two sizes. No spot is compared with another one directly."""

    def apply(x):
        _, high, wide, width = x.shape
        y = layers.Dense(3 * width, use_bias=False)(x)
        far = layers.DepthwiseConv2D(near, padding="same", use_bias=False)(y)  # the same, seen over a larger area
        far = layers.Conv2D(3 * width, 1, groups=3 * heads, use_bias=False)(far)
        y = layers.Reshape((high * wide, 2 * heads, 3 * (width // heads)))(layers.Concatenate()([y, far]))
        q, k, v = ops.split(y, 3, axis=-1)
        q, k = ops.relu(q), ops.relu(k)
        summary = ops.einsum("bnhi,bnhj->bhij", k, v)  # its size does not depend on the picture
        share = ops.sum(q * ops.sum(k, axis=1, keepdims=True), axis=-1, keepdims=True)
        found = ops.einsum("bnhi,bhij->bnhj", q, summary) / (share + 1e-6)
        return conv_norm(width)(layers.Reshape((high, wide, 2 * width))(found))

    return apply


def multi_scale_linear_block(heads, near, ratio):
    """Linear attention at two sizes, then a dense part with a small filter, as in EfficientViT."""

    def apply(x):
        width = x.shape[-1]
        x = x + multi_scale_linear_attention(heads, near)(x)
        y = layers.Dense(width * ratio, activation="hard_swish")(x)
        y = layers.DepthwiseConv2D(3, padding="same", activation="hard_swish")(y)
        return x + conv_norm(width)(y)

    return apply`,
  uniformer_near: `
def uniformer_near(ratio):
    """Learns from the surroundings with a 5x5 filter, as in the first stages of UniFormer."""

    def apply(x):
        width = x.shape[-1]
        x = x + layers.DepthwiseConv2D(3, padding="same")(x)
        y = layers.Dense(width)(layers.BatchNormalization()(x))
        x = x + layers.Dense(width)(layers.DepthwiseConv2D(5, padding="same")(y))
        y = layers.Dense(ratio * width, activation="gelu")(layers.BatchNormalization()(x))
        return x + layers.Dense(width)(y)

    return apply`,
  uniformer_far: `
def uniformer_far(heads, ratio):
    """Every spot looks at every other, as in the last stages of UniFormer."""

    def apply(x):
        shape, width = x.shape[1:], x.shape[-1]
        x = layers.Reshape((-1, width))(x + layers.DepthwiseConv2D(3, padding="same")(x))
        y = layers.LayerNormalization(epsilon=1e-5)(x)
        x = x + layers.MultiHeadAttention(heads, key_dim=width // heads)(y, y)
        y = layers.Dense(ratio * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Reshape(shape)(x + layers.Dense(width)(y))

    return apply`,
};
