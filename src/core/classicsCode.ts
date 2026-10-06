/** Python for the blocks in classics.ts. */
export const CLASSICS_TORCH: Record<string, string> = {
  norm_free: `
class ScaledConv(nn.Conv2d):
    """A convolution that standardizes its own weights, so no batch norm is needed."""

    def __init__(self, inputs, outputs, kernel=1, stride=1, groups=1):
        super().__init__(inputs, outputs, kernel, stride, padding=kernel // 2, groups=groups)
        self.gain = nn.Parameter(torch.ones(outputs, 1, 1, 1))

    def forward(self, x):
        spread, mean = torch.var_mean(self.weight, dim=(1, 2, 3), keepdim=True, unbiased=False)
        scale = (spread * self.weight[0].numel()).clamp(min=1e-4).rsqrt()
        return self._conv_forward(x, (self.weight - mean) * scale * self.gain, self.bias)


def steady_gelu(x):
    """GELU, turned up so that the size of the values stays the same."""
    return nn.functional.gelu(x) * 1.7015


class NormFreeBlock(nn.Module):
    """A residual block without batch norm, as in NFNet. beta brings its input to a standard size."""

    def __init__(self, inputs, outputs, stride, middle, groups, beta):
        super().__init__()
        self.beta = beta
        self.convs = nn.ModuleList([ScaledConv(inputs, middle), ScaledConv(middle, middle, 3, stride, groups), ScaledConv(middle, middle, 3, 1, groups), ScaledConv(middle, outputs)])
        small = outputs // 2
        self.dials = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(outputs, small, 1), nn.ReLU(), nn.Conv2d(small, outputs, 1), nn.Sigmoid())
        self.volume = nn.Parameter(torch.zeros(()))  # starts out as the shortcut alone
        self.shortcut = None
        if stride > 1 or inputs != outputs:
            self.shortcut = nn.Sequential(nn.AvgPool2d(stride, ceil_mode=True) if stride > 1 else nn.Identity(), ScaledConv(inputs, outputs))

    def forward(self, x):
        y = steady_gelu(x) * self.beta
        x = x if self.shortcut is None else self.shortcut(y)
        for i, conv in enumerate(self.convs):
            y = conv(steady_gelu(y) if i else y)
        return x + 0.2 * self.volume * 2 * self.dials(y) * y


class NormFreeStage(nn.Sequential):
    """Norm-free blocks in a row. Each one makes the values a little larger, which the next one undoes."""

    def __init__(self, inputs, outputs, depth, stride, middle, groups):
        blocks = [NormFreeBlock(inputs, outputs, stride, middle, groups, 1.0)]
        for i in range(1, depth):
            blocks.append(NormFreeBlock(outputs, outputs, 1, middle, groups, (1 + i * 0.2**2) ** -0.5))
        super().__init__(*blocks)`,
  high_resolution: `
class SharpBlock(nn.Module):
    """Two 3x3 filters and a shortcut."""

    def __init__(self, width):
        super().__init__()
        self.steps = nn.Sequential(conv_norm(width, width, 3), nn.ReLU(), conv_norm(width, width, 3))

    def forward(self, x):
        return torch.relu(x + self.steps(x))


def resize_path(width, start, end):
    """Bring one size to another: 1x1 filters and enlarging, or 3x3 filters that halve."""
    size = width * 2**start
    if start >= end:
        return nn.Identity() if start == end else nn.Sequential(conv_norm(size, width * 2**end), nn.Upsample(scale_factor=2 ** (start - end)))
    steps = []
    for _ in range(end - start - 1):
        steps += [conv_norm(size, size, 3, 2), nn.ReLU()]
    return nn.Sequential(*steps, conv_norm(size, width * 2**end, 3, 2))


class Exchange(nn.Module):
    """Filter every size on its own, then give each one the sum of all."""

    def __init__(self, width, sizes, blocks, outputs):
        super().__init__()
        self.filters = nn.ModuleList(nn.Sequential(*[SharpBlock(width * 2**j) for _ in range(blocks)]) for j in range(sizes))
        self.paths = nn.ModuleList(nn.ModuleList(resize_path(width, j, i) for j in range(sizes)) for i in range(outputs))

    def forward(self, maps):
        maps = [filter(y) for filter, y in zip(self.filters, maps)]
        return [torch.relu(sum(path(y) for path, y in zip(paths, maps))) for paths in self.paths]


class HighResolution(nn.Module):
    """Keep the full-size picture next to smaller copies that all trade what they find, as in HRNet."""

    def __init__(self, inputs, width, branches, blocks, rounds, every):
        super().__init__()
        self.every = every
        self.enter = nn.Sequential(conv_norm(inputs, width, 3), nn.ReLU())
        self.halve, self.stages = nn.ModuleList(), nn.ModuleList()
        for i in range(1, branches):
            self.halve.append(nn.Sequential(conv_norm(inputs if i == 1 else width * 2 ** (i - 1), width * 2**i, 3, 2), nn.ReLU()))
            last = i == branches - 1 and not every  # then only the full-size copy is still needed
            self.stages.append(nn.Sequential(*[Exchange(width, i + 1, blocks, 1 if last and r == rounds - 1 else i + 1) for r in range(rounds)]))

    def forward(self, x):
        maps, smallest = [self.enter(x)], x
        for halve, stage in zip(self.halve, self.stages):
            maps = stage([*maps, halve(smallest)])
            smallest = maps[-1]
        if not self.every:
            return maps[0]
        return torch.cat([nn.functional.interpolate(y, size=x.shape[2:], mode="bilinear") for y in maps], dim=1)`,
  unireplk: `
class UniRepLKBlock(nn.Module):
    """A very large filter with smaller ones beside it, channel dials and a dense part, as in UniRepLKNet."""

    def __init__(self, width, kernel, extra):
        super().__init__()
        self.filters = nn.ModuleList()
        for size, gap in [(kernel, 1), *extra]:  # after training, all of them can be merged into the large one
            conv = nn.Conv2d(width, width, size, padding=gap * (size // 2), dilation=gap, groups=width, bias=False)
            self.filters.append(nn.Sequential(conv, nn.BatchNorm2d(width)) if extra else conv)
        self.look = nn.Sequential(nn.BatchNorm2d(width), SqueezeExcite(width, max(1, width // 4)))
        self.up, self.down = nn.Conv2d(width, 4 * width, 1), conv_norm(4 * width, width)
        self.boost, self.shift = (nn.Parameter(torch.zeros(4 * width, 1, 1)) for _ in range(2))
        self.scale = nn.Parameter(torch.full((width, 1, 1), 1e-6))  # every block starts out doing almost nothing

    def forward(self, x):
        y = self.look(sum(filter(x) for filter in self.filters))
        y = nn.functional.gelu(self.up(y))
        loud = y.square().sum(dim=(2, 3), keepdim=True).add(1e-12).sqrt()  # channels compete: the loudest are boosted
        y = y + self.boost * y * loud / (loud.mean(dim=1, keepdim=True) + 1e-6) + self.shift
        return x + self.scale * self.down(y)`,
};

export const CLASSICS_KERAS: Record<string, string> = {
  norm_free: `
@keras.saving.register_keras_serializable()
class ScaledConv(layers.Conv2D):
    """A convolution that standardizes its own weights, so no batch norm is needed."""

    def build(self, shape):
        super().build(shape)
        self.gain = self.add_weight(shape=(self.filters,), initializer="ones", name="gain")

    def call(self, x):
        weights = ops.convert_to_tensor(self.kernel)
        inputs = weights.shape[0] * weights.shape[1] * weights.shape[2]
        spread = ops.var(weights, axis=(0, 1, 2), keepdims=True)
        weights = (weights - ops.mean(weights, axis=(0, 1, 2), keepdims=True)) / ops.sqrt(ops.maximum(spread * inputs, 1e-4))
        return ops.conv(x, weights * self.gain, strides=self.strides, padding="same") + self.bias


@keras.saving.register_keras_serializable()
class SkipVolume(layers.Layer):
    """One learned volume for a whole block, starting at zero."""

    def build(self, shape):
        self.volume = self.add_weight(shape=(1,), initializer="zeros", name="volume")

    def call(self, x):
        return x * self.volume


def steady_gelu(x):
    """GELU, turned up so that the size of the values stays the same."""
    return layers.Activation("gelu")(x) * 1.7015


def norm_free_stage(outputs, depth, stride, middle, groups):
    """Residual blocks without batch norm, as in NFNet. Each one undoes the growth of those before it."""

    def apply(x):
        for i in range(depth):
            step = stride if i == 0 else 1
            y = steady_gelu(x) * (1 + i * 0.2**2) ** -0.5
            if step > 1 or x.shape[-1] != outputs:
                x = layers.AveragePooling2D(step, padding="same")(y) if step > 1 else y
                x = ScaledConv(outputs, 1)(x)
            y = ScaledConv(middle, 1)(y)
            y = ScaledConv(middle, 3, strides=step, padding="same", groups=groups)(steady_gelu(y))
            y = ScaledConv(middle, 3, padding="same", groups=groups)(steady_gelu(y))
            y = ScaledConv(outputs, 1)(steady_gelu(y))
            dials = layers.Dense(outputs // 2, activation="relu")(layers.GlobalAveragePooling2D(keepdims=True)(y))
            y = y * layers.Dense(outputs, activation="sigmoid")(dials) * 2
            x = x + SkipVolume()(y) * 0.2
        return x

    return apply`,
  high_resolution: `
def resize_path(x, width, start, end):
    """Bring one size to another: 1x1 filters and enlarging, or 3x3 filters that halve."""
    if start == end:
        return x
    if start > end:
        return layers.UpSampling2D(2 ** (start - end))(conv_norm(width * 2**end)(x))
    for _ in range(end - start - 1):
        x = conv_norm(width * 2**start, 3, 2, "relu")(x)
    return conv_norm(width * 2**end, 3, 2)(x)


def exchange(maps, width, blocks, outputs):
    """Filter every size on its own, then give each one the sum of all."""
    done = []
    for x in maps:
        for _ in range(blocks):
            y = conv_norm(x.shape[-1], 3)(conv_norm(x.shape[-1], 3, act="relu")(x))
            x = layers.Activation("relu")(layers.Add()([x, y]))
        done.append(x)
    return [layers.Activation("relu")(layers.Add()([resize_path(x, width, j, i) for j, x in enumerate(done)])) for i in range(outputs)]


def high_resolution(width, branches, blocks, rounds, every):
    """Keep the full-size picture next to smaller copies that all trade what they find, as in HRNet."""

    def apply(x):
        maps, smallest = [conv_norm(width, 3, act="relu")(x)], x
        for i in range(1, branches):
            maps = [*maps, conv_norm(width * 2**i, 3, 2, "relu")(smallest)]
            for r in range(rounds):
                last = i == branches - 1 and r == rounds - 1 and not every  # then only the full-size copy is still needed
                maps = exchange(maps, width, blocks, 1 if last else i + 1)
            smallest = maps[-1]
        if not every:
            return maps[0]
        return layers.Concatenate()([maps[0]] + [layers.UpSampling2D(2**i, interpolation="bilinear")(y) for i, y in enumerate(maps) if i])

    return apply`,
  unireplk: `
def unireplk_block(kernel, extra):
    """A very large filter with smaller ones beside it, channel dials and a dense part, as in UniRepLKNet."""

    def apply(x):
        width, seen = x.shape[-1], []
        for size, gap in [(kernel, 1), *extra]:  # after training, all of them can be merged into the large one
            y = layers.DepthwiseConv2D(size, padding="same", dilation_rate=gap, use_bias=False)(x)
            seen.append(layers.BatchNormalization()(y) if extra else y)
        y = layers.BatchNormalization()(layers.Add()(seen) if extra else seen[0])
        y = squeeze_excite(max(1, width // 4))(y)
        y = Compete()(layers.Dense(4 * width, activation="gelu")(y))
        return x + Scale()(conv_norm(width)(y))

    return apply`,
};
