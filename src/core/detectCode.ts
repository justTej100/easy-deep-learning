/** Python for the blocks in detect.ts. */
export const DETECT_TORCH: Record<string, string> = {
  cross_stage: `
class CrossStageBlock(nn.Module):
    """One path works, the other goes straight to the end, as in YOLOX."""

    def __init__(self, inputs, outputs, depth, add):
        super().__init__()
        half = max(1, outputs // 2)
        self.add = add
        self.start, self.bypass = conv_block(inputs, half), conv_block(inputs, half)
        self.steps = nn.ModuleList(nn.Sequential(conv_block(half, half), conv_block(half, half, 3)) for _ in range(depth))
        self.join = conv_block(2 * half, outputs)

    def forward(self, x):
        y = self.start(x)
        for step in self.steps:
            y = y + step(y) if self.add else step(y)
        return self.join(torch.cat([y, self.bypass(x)], dim=1))`,
  decoupled: `
class DecoupledHead(nn.Module):
    """One branch for what an object is, one for where it is, as in YOLOX."""

    def __init__(self, inputs, filters, depth):
        super().__init__()
        self.start = conv_block(inputs, filters)
        self.what = nn.Sequential(*[conv_block(filters, filters, 3) for _ in range(depth)])
        self.where = nn.Sequential(*[conv_block(filters, filters, 3) for _ in range(depth)])

    def forward(self, x):
        x = self.start(x)
        return torch.cat([self.what(x), self.where(x)], dim=1)`,
  elan: `
class ELANBlock(nn.Module):
    """A chain of convolutions; results from along the way are stacked, as in YOLOv7."""

    def __init__(self, inputs, outputs, inner, rounds, neck):
        super().__init__()
        thin = max(1, inner // 2) if neck else inner
        each = 1 if neck else 2  # convolutions between two results that are kept
        self.bypass, self.start = conv_block(inputs, inner), conv_block(inputs, inner)
        widths = [inner] + [thin] * (2 * rounds)
        convs = [conv_block(a, b, 3) for a, b in zip(widths, widths[1:])]
        self.steps = nn.ModuleList(nn.Sequential(*convs[i : i + each]) for i in range(0, len(convs), each))
        self.join = conv_block(2 * inner + len(self.steps) * thin, outputs)

    def forward(self, x):
        kept = [self.bypass(x), self.start(x)]
        for step in self.steps:
            kept.append(step(kept[-1]))
        return self.join(torch.cat(kept, dim=1))`,
  pool_and_conv: `
class PoolAndConv(nn.Module):
    """Halve the maps with a max pool and with a convolution, and keep both, as in YOLOv7."""

    def __init__(self, inputs, outputs):
        super().__init__()
        half = max(1, outputs // 2)
        self.conv = nn.Sequential(conv_block(inputs, half), conv_block(half, half, 3, 2))
        self.pool = nn.Sequential(nn.MaxPool2d(2), conv_block(inputs, outputs - half))

    def forward(self, x):
        return torch.cat([self.conv(x), self.pool(x)], dim=1)`,
  split_down: `
class SplitDown(nn.Module):
    """Halve half of the channels with a convolution and the rest with a max pool, as in YOLOv9."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.half = inputs // 2
        half = max(1, outputs // 2)
        self.blur = nn.AvgPool2d(2, stride=1)
        self.conv = conv_block(self.half, half, 3, 2)
        self.pool = nn.Sequential(nn.MaxPool2d(3, stride=2, padding=1), conv_block(inputs - self.half, outputs - half))

    def forward(self, x):
        x = self.blur(x)
        return torch.cat([self.conv(x[:, : self.half]), self.pool(x[:, self.half :])], dim=1)`,
  gelan: `
class TwinConv(nn.Module):
    """A 3x3 and a 1x1 convolution side by side. They can be merged into one after training."""

    def __init__(self, channels):
        super().__init__()
        self.large = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
        self.small = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        return nn.functional.silu(self.large(x) + self.small(x))


class TwoPathStep(nn.Module):
    """One path works, the other goes straight to the end; then one more convolution."""

    def __init__(self, channels, depth):
        super().__init__()
        half = max(1, channels // 2)
        self.start, self.bypass = conv_block(channels, half), conv_block(channels, half)
        self.steps = nn.ModuleList(nn.Sequential(TwinConv(half), conv_block(half, half, 3)) for _ in range(depth))
        self.join = nn.Sequential(conv_block(2 * half, channels), conv_block(channels, channels, 3))

    def forward(self, x):
        y = self.start(x)
        for step in self.steps:
            y = y + step(y)
        return self.join(torch.cat([y, self.bypass(x)], dim=1))


class GELANBlock(nn.Module):
    """Half the channels go through two steps in a row; every result is kept, as in YOLOv9."""

    def __init__(self, inputs, outputs, inner, depth):
        super().__init__()
        half = inner // 2
        self.split = conv_block(inputs, 2 * half)
        self.steps = nn.ModuleList(TwoPathStep(half, depth) for _ in range(2))
        self.join = conv_block(4 * half, outputs)

    def forward(self, x):
        kept = list(self.split(x).chunk(2, dim=1))
        for step in self.steps:
            kept.append(step(kept[-1]))
        return self.join(torch.cat(kept, dim=1))`,
  filter_each: `
def filter_each(channels, kernel=3, stride=1):
    """One filter per channel, and batch norm."""
    return nn.Sequential(nn.Conv2d(channels, channels, kernel, stride, padding=kernel // 2, groups=channels, bias=False), nn.BatchNorm2d(channels))`,
  inverted_csp: `
class WideFilter(nn.Module):
    """A 7x7 and a 3x3 filter per channel, added up. They can be merged into one after training."""

    def __init__(self, channels):
        super().__init__()
        self.large, self.small = filter_each(channels, 7), filter_each(channels, 3)

    def forward(self, x):
        return self.large(x) + self.small(x)


class InvertedCSP(nn.Module):
    """Half the channels go through cheap inverted blocks; every stage is kept, as in YOLOv10."""

    def __init__(self, inputs, outputs, depth, wide):
        super().__init__()
        half = max(1, outputs // 2)
        self.split = conv_block(inputs, 2 * half)
        self.steps = nn.ModuleList(
            nn.Sequential(
                filter_each(half), nn.SiLU(),
                conv_block(half, 2 * half),
                WideFilter(2 * half) if wide else filter_each(2 * half), nn.SiLU(),
                conv_block(2 * half, half),
                filter_each(half), nn.SiLU(),
            )
            for _ in range(depth)
        )
        self.join = conv_block((2 + depth) * half, outputs)

    def forward(self, x):
        parts = list(self.split(x).chunk(2, dim=1))
        for step in self.steps:
            parts.append(parts[-1] + step(parts[-1]))
        return self.join(torch.cat(parts, dim=1))`,
  separate_down: `
class SeparateDown(nn.Module):
    """Change the channels first, then shrink each one on its own, as in YOLOv10."""

    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.mix = conv_block(inputs, outputs)
        self.shrink = filter_each(outputs, 3, stride)

    def forward(self, x):
        return self.shrink(self.mix(x))`,
};

export const DETECT_KERAS: Record<string, string> = {
  cross_stage: `
def cross_stage_block(outputs, depth, add):
    """One path works, the other goes straight to the end, as in YOLOX."""
    half = max(1, outputs // 2)

    def apply(x):
        y = conv_block(half)(x)
        for _ in range(depth):
            step = conv_block(half, 3)(conv_block(half)(y))
            y = layers.Add()([y, step]) if add else step
        return conv_block(outputs)(layers.Concatenate()([y, conv_block(half)(x)]))

    return apply`,
  decoupled: `
def decoupled_head(filters, depth):
    """One branch for what an object is, one for where it is, as in YOLOX."""

    def apply(x):
        x = conv_block(filters)(x)
        what = where = x
        for _ in range(depth):
            what, where = conv_block(filters, 3)(what), conv_block(filters, 3)(where)
        return layers.Concatenate()([what, where])

    return apply`,
  elan: `
def elan_block(outputs, inner, rounds, neck):
    """A chain of convolutions; results from along the way are stacked, as in YOLOv7."""
    thin = max(1, inner // 2) if neck else inner

    def apply(x):
        kept = [conv_block(inner)(x), conv_block(inner)(x)]
        y = kept[-1]
        for i in range(2 * rounds):
            y = conv_block(thin, 3)(y)
            if neck or i % 2 == 1:
                kept.append(y)
        return conv_block(outputs)(layers.Concatenate()(kept))

    return apply`,
  pool_and_conv: `
def pool_and_conv(outputs):
    """Halve the maps with a max pool and with a convolution, and keep both, as in YOLOv7."""
    half = max(1, outputs // 2)

    def apply(x):
        conv = conv_block(half, 3, 2)(conv_block(half)(x))
        pool = conv_block(outputs - half)(layers.MaxPooling2D(2)(x))
        return layers.Concatenate()([conv, pool])

    return apply`,
  split_down: `
def split_down(outputs):
    """Halve half of the channels with a convolution and the rest with a max pool, as in YOLOv9."""
    half = max(1, outputs // 2)

    def apply(x):
        cut = x.shape[-1] // 2
        x = layers.AveragePooling2D(2, strides=1)(x)
        conv = conv_block(half, 3, 2)(x[..., :cut])
        pool = conv_block(outputs - half)(layers.MaxPooling2D(3, strides=2, padding="same")(x[..., cut:]))
        return layers.Concatenate()([conv, pool])

    return apply`,
  gelan: `
def twin_conv(channels):
    """A 3x3 and a 1x1 convolution side by side. They can be merged into one after training."""

    def apply(x):
        large, small = (layers.BatchNormalization()(layers.Conv2D(channels, k, padding="same", use_bias=False)(x)) for k in (3, 1))
        return layers.Activation("silu")(layers.Add()([large, small]))

    return apply


def two_path_step(channels, depth):
    """One path works, the other goes straight to the end; then one more convolution."""
    half = max(1, channels // 2)

    def apply(x):
        y = conv_block(half)(x)
        for _ in range(depth):
            y = layers.Add()([y, conv_block(half, 3)(twin_conv(half)(y))])
        y = layers.Concatenate()([y, conv_block(half)(x)])
        return conv_block(channels, 3)(conv_block(channels)(y))

    return apply


def gelan_block(outputs, inner, depth):
    """Half the channels go through two steps in a row; every result is kept, as in YOLOv9."""
    half = inner // 2

    def apply(x):
        x = conv_block(2 * half)(x)
        kept = [x[..., :half], x[..., half:]]
        for _ in range(2):
            kept.append(two_path_step(half, depth)(kept[-1]))
        return conv_block(outputs)(layers.Concatenate()(kept))

    return apply`,
  filter_each: `
def filter_each(kernel=3, stride=1, act=None):
    """One filter per channel, batch norm and an optional activation."""

    def apply(x):
        x = layers.DepthwiseConv2D(kernel, strides=stride, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        return layers.Activation(act)(x) if act else x

    return apply`,
  inverted_csp: `
def inverted_csp(outputs, depth, wide):
    """Half the channels go through cheap inverted blocks; every stage is kept, as in YOLOv10."""
    half = max(1, outputs // 2)

    def step(x):
        y = conv_block(2 * half)(filter_each(3, act="silu")(x))
        if wide:  # a 7x7 and a 3x3 filter side by side
            y = layers.Activation("silu")(layers.Add()([filter_each(7)(y), filter_each(3)(y)]))
        else:
            y = filter_each(3, act="silu")(y)
        return layers.Add()([x, filter_each(3, act="silu")(conv_block(half)(y))])

    def apply(x):
        x = conv_block(2 * half)(x)
        parts = [x[..., :half], x[..., half:]]
        for _ in range(depth):
            parts.append(step(parts[-1]))
        return conv_block(outputs)(layers.Concatenate()(parts))

    return apply`,
  separate_down: `
def separate_down(outputs, stride):
    """Change the channels first, then shrink each one on its own, as in YOLOv10."""

    def apply(x):
        return filter_each(3, stride)(conv_block(outputs)(x))

    return apply`,
};
