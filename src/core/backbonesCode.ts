/** Python for the blocks in backbones.ts. */
export const BACKBONES_TORCH: Record<string, string> = {
  res2net: `
class Res2NetBlock(nn.Module):
    """Filter the channels piece by piece, passing each result on to the next piece, as in Res2Net."""

    def __init__(self, inputs, outputs, stride, parts, piece):
        super().__init__()
        self.piece = piece
        self.start = nn.Sequential(conv_norm(inputs, piece * parts), nn.ReLU())
        self.filters = nn.ModuleList(nn.Sequential(conv_norm(piece, piece, 3, stride), nn.ReLU()) for _ in range(parts - 1))
        self.end = conv_norm(piece * parts, outputs)
        self.same = stride == 1 and inputs == outputs
        self.shortcut = nn.Identity() if self.same else conv_norm(inputs, outputs, 1, stride)
        self.rest = nn.Identity() if self.same else nn.AvgPool2d(3, stride, padding=1)

    def forward(self, x):
        *pieces, rest = self.start(x).split(self.piece, dim=1)
        done = []
        for piece, filter in zip(pieces, self.filters):
            # where the size changes, the pieces are filtered on their own
            done.append(filter(piece + done[-1] if done and self.same else piece))
        y = torch.cat([*done, self.rest(rest)], dim=1)
        return torch.relu(self.end(y) + self.shortcut(x))`,
  selective: `
class SelectiveKernel(nn.Module):
    """Filter at several sizes; every channel picks how much of each to use, as in SKNet."""

    def __init__(self, inputs, outputs, stride, groups, paths, small):
        super().__init__()
        width = max(1, outputs // 2)
        self.start = nn.Sequential(conv_norm(inputs, width), nn.ReLU())
        self.paths = nn.ModuleList()
        for gap in range(1, paths + 1):  # gaps make a 3x3 filter reach as far as a larger one
            conv = nn.Conv2d(width, width, 3, stride, padding=gap, dilation=gap, groups=groups, bias=False)
            self.paths.append(nn.Sequential(conv, nn.BatchNorm2d(width), nn.ReLU()))
        self.squeeze = nn.Sequential(conv_norm(width, small), nn.ReLU())
        self.choose = nn.ModuleList(nn.Conv2d(small, width, 1) for _ in range(paths))
        self.end = conv_norm(width, outputs)
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        y = self.start(x)
        seen = torch.stack([path(y) for path in self.paths])
        summary = self.squeeze(seen.sum(0).mean((2, 3), keepdim=True))
        share = torch.stack([choose(summary) for choose in self.choose]).softmax(0)
        return torch.relu(self.end((seen * share).sum(0)) + self.shortcut(x))`,
  eca: `
class ECABlock(nn.Module):
    """A residual block whose channels are turned up or down by looking at a few neighbors, as in ECA-Net."""

    def __init__(self, inputs, outputs, stride, style, near):
        super().__init__()
        if style == "bottleneck":
            small = max(1, outputs // 4)
            self.steps = nn.Sequential(conv_norm(inputs, small), nn.ReLU(), conv_norm(small, small, 3, stride), nn.ReLU(), conv_norm(small, outputs))
        else:
            self.steps = nn.Sequential(conv_norm(inputs, outputs, 3, stride), nn.ReLU(), conv_norm(outputs, outputs, 3))
        self.near = nn.Conv1d(1, 1, near, padding=near // 2, bias=False)
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        y = self.steps(x)
        average = y.mean((2, 3)).unsqueeze(1)  # the channels, side by side
        scale = torch.sigmoid(self.near(average)).transpose(1, 2).unsqueeze(-1)
        return torch.relu(y * scale + self.shortcut(x))`,
  coord: `
class CoordinateAttention(nn.Module):
    """Turn every row and every column of each channel up or down."""

    def __init__(self, channels, small):
        super().__init__()
        self.squeeze = nn.Sequential(nn.Conv1d(channels, small, 1), nn.BatchNorm1d(small), nn.Hardswish())
        self.rows, self.columns = nn.Conv1d(small, channels, 1), nn.Conv1d(small, channels, 1)

    def forward(self, x):
        height, width = x.shape[2:]
        y = self.squeeze(torch.cat([x.mean(3), x.mean(2)], dim=2))
        rows, columns = y.split([height, width], dim=2)
        return x * torch.sigmoid(self.rows(rows)).unsqueeze(3) * torch.sigmoid(self.columns(columns)).unsqueeze(2)


class CoordBlock(nn.Module):
    """The block of MobileNetV2 with coordinate attention in the middle."""

    def __init__(self, inputs, outputs, expand, stride, small):
        super().__init__()
        wide = inputs * expand
        self.steps = nn.Sequential(
            conv_norm(inputs, wide), nn.ReLU6(), conv_norm(wide, wide, 3, stride, groups=wide), nn.ReLU6(), CoordinateAttention(wide, small), conv_norm(wide, outputs)
        )
        self.shortcut = stride == 1 and inputs == outputs

    def forward(self, x):
        return x + self.steps(x) if self.shortcut else self.steps(x)`,
  replk: `
class RepLKBlock(nn.Module):
    """One very large filter per channel, then a small dense network, as in RepLKNet."""

    def __init__(self, width, kernel, small):
        super().__init__()
        self.start = nn.Sequential(nn.BatchNorm2d(width), conv_norm(width, width), nn.ReLU())
        self.large = conv_norm(width, width, kernel, groups=width)
        self.small = conv_norm(width, width, 5, groups=width) if small else None  # can be merged into the large one later
        self.end = conv_norm(width, width)
        self.dense = nn.Sequential(nn.BatchNorm2d(width), conv_norm(width, 4 * width), nn.GELU(), conv_norm(4 * width, width))

    def forward(self, x):
        y = self.start(x)
        y = self.large(y) if self.small is None else self.large(y) + self.small(y)
        x = x + self.end(torch.relu(y))
        return x + self.dense(x)`,
  volume: `
class ChannelVolume(nn.Module):
    """One learned volume per channel, starting out quiet."""

    def __init__(self, channels, start):
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels, 1, 1), start))

    def forward(self, x):
        return x * self.scale`,
  large_kernel: `
class LargeKernelBlock(nn.Module):
    """Large kernel attention and a dense part, as in the Visual Attention Network."""

    def __init__(self, width, ratio):
        super().__init__()
        wide = width * ratio
        self.norm = nn.BatchNorm2d(width)
        self.start = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU())
        self.look = nn.Sequential(  # together these reach 21 pixels
            nn.Conv2d(width, width, 5, padding=2, groups=width), nn.Conv2d(width, width, 7, padding=9, dilation=3, groups=width), nn.Conv2d(width, width, 1)
        )
        self.end = nn.Conv2d(width, width, 1)
        self.dense = nn.Sequential(
            nn.BatchNorm2d(width), nn.Conv2d(width, wide, 1), nn.Conv2d(wide, wide, 3, padding=1, groups=wide), nn.GELU(), nn.Conv2d(wide, width, 1), ChannelVolume(width, 0.01)
        )
        self.volume = ChannelVolume(width, 0.01)

    def forward(self, x):
        normed = self.norm(x)
        y = self.start(normed)
        x = x + self.volume(self.end(y * self.look(y)) + normed)
        return x + self.dense(x)`,
  inception_next: `
class InceptionNeXtBlock(nn.Module):
    """A small square, a wide strip and a tall strip, each on an eighth of the channels, as in InceptionNeXt."""

    def __init__(self, width, band, ratio):
        super().__init__()
        part = width // 8
        self.sizes = [width - 3 * part, part, part, part]
        self.square = nn.Conv2d(part, part, 3, padding=1, groups=part)
        self.wide = nn.Conv2d(part, part, (1, band), padding=(0, band // 2), groups=part)
        self.tall = nn.Conv2d(part, part, (band, 1), padding=(band // 2, 0), groups=part)
        self.dense = nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, ratio * width, 1), nn.GELU(), nn.Conv2d(ratio * width, width, 1), ChannelVolume(width, 1e-6))

    def forward(self, x):
        rest, a, b, c = x.split(self.sizes, dim=1)
        return x + self.dense(torch.cat([rest, self.square(a), self.wide(b), self.tall(c)], dim=1))`,
  universal: `
class UniversalBottleneck(nn.Module):
    """Widen and narrow, with an optional filter before and in the middle, as in MobileNetV4."""

    def __init__(self, inputs, outputs, expand, start, middle, stride):
        super().__init__()
        wide = inputs * expand
        steps = [conv_norm(inputs, inputs, start, 1 if middle else stride, groups=inputs)] if start else []
        steps += [conv_norm(inputs, wide), nn.ReLU()]
        steps += [conv_norm(wide, wide, middle, stride, groups=wide), nn.ReLU()] if middle else []
        self.steps = nn.Sequential(*steps, conv_norm(wide, outputs))
        self.shortcut = stride == 1 and inputs == outputs

    def forward(self, x):
        return x + self.steps(x) if self.shortcut else self.steps(x)`,
  non_local: `
class NonLocal(nn.Module):
    """Every spot looks at all others and adds what it finds in similar places."""

    def __init__(self, channels, fewer):
        super().__init__()
        small = max(1, channels // 2)
        self.shrink = nn.MaxPool2d(2) if fewer else nn.Identity()
        self.ask, self.key, self.value = (nn.Conv2d(channels, small, 1) for _ in range(3))
        self.out, self.norm = nn.Conv2d(small, channels, 1), nn.BatchNorm2d(channels)
        nn.init.zeros_(self.norm.weight)  # starts out changing nothing

    def forward(self, x):
        near = self.shrink(x)
        ask, key, value = (y.flatten(2).transpose(1, 2) for y in (self.ask(x), self.key(near), self.value(near)))
        match = torch.softmax(ask @ key.transpose(1, 2) / ask.shape[-1] ** 0.5, dim=-1)
        found = (match @ value).transpose(1, 2).unflatten(2, x.shape[2:])
        return x + self.norm(self.out(found))`,
};

export const BACKBONES_KERAS: Record<string, string> = {
  res2net: `
def res2net_block(outputs, stride, parts, piece):
    """Filter the channels piece by piece, passing each result on to the next piece, as in Res2Net."""

    def apply(x):
        same = stride == 1 and x.shape[-1] == outputs
        *pieces, rest = ops.split(conv_norm(piece * parts, act="relu")(x), parts, axis=-1)
        done = []
        for y in pieces:  # where the size changes, the pieces are filtered on their own
            done.append(conv_norm(piece, 3, stride, "relu")(y + done[-1] if done and same else y))
        rest = rest if same else layers.AveragePooling2D(3, strides=stride, padding="same")(rest)
        y = conv_norm(outputs)(layers.Concatenate()([*done, rest]))
        return layers.Activation("relu")(y + (x if same else conv_norm(outputs, 1, stride)(x)))

    return apply`,
  selective: `
def selective_kernel(outputs, stride, groups, paths, small):
    """Filter at several sizes; every channel picks how much of each to use, as in SKNet."""
    width = max(1, outputs // 2)

    def apply(x):
        y = conv_norm(width, act="relu")(x)
        seen = []
        for gap in range(1, paths + 1):  # gaps make a 3x3 filter reach as far as a larger one
            z = layers.Conv2D(width, 3, padding="same", dilation_rate=gap, groups=groups, use_bias=False)(y)
            seen.append(layers.Activation("relu")(layers.BatchNormalization()(z[:, ::stride, ::stride])))
        summary = conv_norm(small, act="relu")(ops.mean(sum(seen), axis=(1, 2), keepdims=True))
        share = ops.softmax(ops.stack([layers.Dense(width)(summary) for _ in seen]), axis=0)
        y = conv_norm(outputs)(ops.sum(ops.stack(seen) * share, axis=0))
        same = stride == 1 and x.shape[-1] == outputs
        return layers.Activation("relu")(y + (x if same else conv_norm(outputs, 1, stride)(x)))

    return apply`,
  eca: `
def eca_block(outputs, stride, style, near):
    """A residual block whose channels are turned up or down by looking at a few neighbors, as in ECA-Net."""

    def apply(x):
        if style == "bottleneck":
            small = max(1, outputs // 4)
            y = conv_norm(outputs)(conv_norm(small, 3, stride, "relu")(conv_norm(small, act="relu")(x)))
        else:
            y = conv_norm(outputs, 3)(conv_norm(outputs, 3, stride, "relu")(x))
        average = layers.Reshape((outputs, 1))(layers.GlobalAveragePooling2D()(y))  # the channels, side by side
        scale = layers.Conv1D(1, near, padding="same", use_bias=False, activation="sigmoid")(average)
        y = y * layers.Reshape((1, 1, outputs))(scale)
        same = stride == 1 and x.shape[-1] == outputs
        return layers.Activation("relu")(y + (x if same else conv_norm(outputs, 1, stride)(x)))

    return apply`,
  coord: `
def coordinate_attention(small):
    """Turn every row and every column of each channel up or down."""

    def apply(x):
        height, channels = x.shape[1], x.shape[-1]
        y = layers.Dense(small)(ops.concatenate([ops.mean(x, axis=2), ops.mean(x, axis=1)], axis=1))
        y = layers.Activation("hard_swish")(layers.BatchNormalization()(y))
        rows = layers.Dense(channels, activation="sigmoid")(y[:, :height])
        columns = layers.Dense(channels, activation="sigmoid")(y[:, height:])
        return x * rows[:, :, None] * columns[:, None]

    return apply


def coord_block(outputs, expand, stride, small):
    """The block of MobileNetV2 with coordinate attention in the middle."""

    def apply(x):
        y = conv_norm(x.shape[-1] * expand, act="relu6")(x)
        y = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(y)
        y = layers.Activation("relu6")(layers.BatchNormalization()(y))
        y = conv_norm(outputs)(coordinate_attention(small)(y))
        return x + y if stride == 1 and x.shape[-1] == outputs else y

    return apply`,
  replk: `
def replk_block(kernel, small):
    """One very large filter per channel, then a small dense network, as in RepLKNet."""

    def alone(size):
        return lambda x: layers.BatchNormalization()(layers.DepthwiseConv2D(size, padding="same", use_bias=False)(x))

    def apply(x):
        width = x.shape[-1]
        y = conv_norm(width, act="relu")(layers.BatchNormalization()(x))
        y = alone(kernel)(y) + alone(5)(y) if small else alone(kernel)(y)  # the small one can be merged into the large one later
        x = x + conv_norm(width)(layers.Activation("relu")(y))
        return x + conv_norm(width)(conv_norm(4 * width, act="gelu")(layers.BatchNormalization()(x)))

    return apply`,
  volume: `
@keras.saving.register_keras_serializable()
class ChannelVolume(layers.Layer):
    """One learned volume per channel, starting out quiet."""

    def __init__(self, start, **kwargs):
        super().__init__(**kwargs)
        self.start = start

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(self.start))

    def call(self, x):
        return x * self.scale

    def get_config(self):
        return {**super().get_config(), "start": self.start}`,
  large_kernel: `
def large_kernel_block(ratio):
    """Large kernel attention and a dense part, as in the Visual Attention Network."""

    def apply(x):
        width = x.shape[-1]
        normed = layers.BatchNormalization()(x)
        y = layers.Dense(width, activation="gelu")(normed)
        look = layers.DepthwiseConv2D(5, padding="same")(y)  # together these reach 21 pixels
        look = layers.Dense(width)(layers.DepthwiseConv2D(7, padding="same", dilation_rate=3)(look))
        x = x + ChannelVolume(0.01)(layers.Dense(width)(y * look) + normed)
        y = layers.Dense(width * ratio)(layers.BatchNormalization()(x))
        y = layers.DepthwiseConv2D(3, padding="same", activation="gelu")(y)
        return x + ChannelVolume(0.01)(layers.Dense(width)(y))

    return apply`,
  inception_next: `
def inception_next_block(band, ratio):
    """A small square, a wide strip and a tall strip, each on an eighth of the channels, as in InceptionNeXt."""

    def apply(x):
        width, part = x.shape[-1], x.shape[-1] // 8
        rest, *parts = ops.split(x, [width - 3 * part, width - 2 * part, width - part], axis=-1)
        parts = [layers.DepthwiseConv2D(size, padding="same")(y) for size, y in zip([(3, 3), (1, band), (band, 1)], parts)]
        y = layers.BatchNormalization()(layers.Concatenate()([rest, *parts]))
        return x + ChannelVolume(1e-6)(layers.Dense(width)(layers.Dense(ratio * width, activation="gelu")(y)))

    return apply`,
  universal: `
def universal_bottleneck(outputs, expand, start, middle, stride):
    """Widen and narrow, with an optional filter before and in the middle, as in MobileNetV4."""

    def alone(size, step):
        return lambda x: layers.BatchNormalization()(layers.DepthwiseConv2D(size, strides=step, padding="same", use_bias=False)(x))

    def apply(x):
        y = alone(start, 1 if middle else stride)(x) if start else x
        y = conv_norm(x.shape[-1] * expand, act="relu")(y)
        y = layers.Activation("relu")(alone(middle, stride)(y)) if middle else y
        y = conv_norm(outputs)(y)
        return x + y if stride == 1 and x.shape[-1] == outputs else y

    return apply`,
  non_local: `
def non_local(fewer):
    """Every spot looks at all others and adds what it finds in similar places."""

    def apply(x):
        channels, small = x.shape[-1], max(1, x.shape[-1] // 2)
        near = layers.MaxPooling2D(2)(x) if fewer else x
        ask, key, value = (layers.Reshape((-1, small))(layers.Dense(small)(y)) for y in (x, near, near))
        match = ops.softmax(ops.matmul(ask, ops.transpose(key, (0, 2, 1))) / small**0.5, axis=-1)
        found = layers.Reshape(x.shape[1:3] + (small,))(ops.matmul(match, value))
        return x + layers.BatchNormalization(gamma_initializer="zeros")(layers.Dense(channels)(found))  # starts out changing nothing

    return apply`,
};
