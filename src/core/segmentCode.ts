/** Python for the blocks in segment.ts. */
export const SEGMENT_TORCH: Record<string, string> = {
  atrous_pyramid: `
def spread_filter(inputs, outputs, kernel=1, gap=1, groups=1):
    """A filter with gaps between its pixels, batch norm and ReLU."""
    conv = nn.Conv2d(inputs, outputs, kernel, padding=gap * (kernel // 2), dilation=gap, groups=groups, bias=False)
    return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU())


class AtrousPyramid(nn.Module):
    """Look at every spot at five scales side by side, as in DeepLab (ASPP)."""

    def __init__(self, inputs, outputs, gap, light=False):
        super().__init__()

        def spread(gap):
            if not light:
                return spread_filter(inputs, outputs, 3, gap)
            return nn.Sequential(spread_filter(inputs, inputs, 3, gap, groups=inputs), spread_filter(inputs, outputs))

        self.lanes = nn.ModuleList([spread_filter(inputs, outputs), *(spread(gap * i) for i in (1, 2, 3))])
        self.whole, self.merge = spread_filter(inputs, outputs), spread_filter(5 * outputs, outputs)

    def forward(self, x):
        whole = self.whole(x.mean((2, 3), keepdim=True)).expand(-1, -1, *x.shape[2:])
        return self.merge(torch.cat([*(lane(x) for lane in self.lanes), whole], dim=1))`,
  nested_u: `
class NestedUBlock(nn.Module):
    """A small U-Net with a skip connection around it, as in U²-Net."""

    def __init__(self, inputs, outputs, inner, levels, gaps=False):
        super().__init__()

        def step(inputs, outputs, gap=1):
            return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=gap, dilation=gap), nn.BatchNorm2d(outputs), nn.ReLU())

        spread = [2**i if gaps else 1 for i in range(levels - 1)]
        self.gaps, self.start = gaps, step(inputs, outputs)
        self.down = nn.ModuleList(step(inner if i else outputs, inner, gap) for i, gap in enumerate(spread))
        self.bottom = step(inner, inner, 2 ** (levels - 1) if gaps else 2)
        self.up = nn.ModuleList(step(2 * inner, inner if i else outputs, gap) for i, gap in enumerate(spread))

    def forward(self, x):
        start = x = self.start(x)
        seen = []
        for i, down in enumerate(self.down):
            if i and not self.gaps:
                x = nn.functional.max_pool2d(x, 2, ceil_mode=True)
            x = down(x)
            seen.append(x)
        x = self.bottom(x)
        for up, detail in zip(reversed(self.up), reversed(seen)):
            if x.shape != detail.shape:
                x = nn.functional.interpolate(x, size=detail.shape[2:], mode="bilinear")
            x = up(torch.cat([x, detail], dim=1))
        return x + start`,
  strip_attention: `
class StripAttention(nn.Module):
    """Long thin filters decide what gets through, then a dense part with a small filter, as in SegNeXt."""

    def __init__(self, width, ratio):
        super().__init__()

        def alone(channels, *kernel):  # one filter per channel
            return nn.Conv2d(channels, channels, kernel, padding="same", groups=channels)

        self.norm1, self.norm2 = nn.BatchNorm2d(width), nn.BatchNorm2d(width)
        self.start, self.near = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU()), alone(width, 5, 5)
        self.strips = nn.ModuleList(nn.Sequential(alone(width, 1, size), alone(width, size, 1)) for size in (7, 11, 21))
        self.mix, self.out = nn.Conv2d(width, width, 1), nn.Conv2d(width, width, 1)
        wide = ratio * width
        self.dense = nn.Sequential(nn.Conv2d(width, wide, 1), alone(wide, 3, 3), nn.GELU(), nn.Conv2d(wide, width, 1))
        self.dial1, self.dial2 = (nn.Parameter(torch.full((width, 1, 1), 0.01)) for _ in range(2))

    def forward(self, x):
        y = self.norm1(x)
        value = self.start(y)
        near = self.near(value)
        share = self.mix(near + sum(strip(near) for strip in self.strips))
        x = x + self.dial1 * (y + self.out(share * value))
        return x + self.dial2 * self.dense(self.norm2(x))`,
};

export const SEGMENT_KERAS: Record<string, string> = {
  atrous_pyramid: `
def atrous_pyramid(outputs, gap, light=False):
    """Look at every spot at five scales side by side, as in DeepLab (ASPP)."""

    def finish(x):
        return layers.ReLU()(layers.BatchNormalization()(x))

    def mix(x):
        return finish(layers.Conv2D(outputs, 1, use_bias=False)(x))

    def spread(x, gap):
        if not light:
            return finish(layers.Conv2D(outputs, 3, padding="same", dilation_rate=gap, use_bias=False)(x))
        return mix(finish(layers.DepthwiseConv2D(3, padding="same", dilation_rate=gap, use_bias=False)(x)))

    def apply(x):
        whole = mix(layers.GlobalAveragePooling2D(keepdims=True)(x))
        whole = layers.UpSampling2D((x.shape[1], x.shape[2]))(whole)
        return mix(layers.Concatenate()([mix(x), *(spread(x, gap * i) for i in (1, 2, 3)), whole]))

    return apply`,
  nested_u: `
def nested_u_block(outputs, inner, levels, gaps=False):
    """A small U-Net with a skip connection around it, as in U²-Net."""

    def step(x, outputs, gap=1):
        x = layers.Conv2D(outputs, 3, padding="same", dilation_rate=gap)(x)
        return layers.ReLU()(layers.BatchNormalization()(x))

    def apply(x):
        start = x = step(x, outputs)
        seen = []
        for i in range(levels - 1):
            if i and not gaps:
                x = layers.MaxPooling2D(2, padding="same")(x)
            x = step(x, inner, 2**i if gaps else 1)
            seen.append(x)
        x = step(x, inner, 2 ** (levels - 1) if gaps else 2)
        for i in reversed(range(levels - 1)):
            size = (seen[i].shape[1], seen[i].shape[2])
            if (x.shape[1], x.shape[2]) != size:
                x = ops.image.resize(x, size, interpolation="bilinear")
            x = step(layers.Concatenate()([x, seen[i]]), inner if i else outputs, 2**i if gaps else 1)
        return x + start

    return apply`,
  strip_attention: `
@keras.saving.register_keras_serializable()
class SoftDial(layers.Layer):
    """One volume dial per channel that starts at 0.01."""

    def build(self, shape):
        self.dial = self.add_weight(shape=shape[-1:], initializer=keras.initializers.Constant(0.01))

    def call(self, x):
        return x * self.dial


def strip_attention(ratio):
    """Long thin filters decide what gets through, then a dense part with a small filter, as in SegNeXt."""

    def alone(x, *kernel):  # one filter per channel
        return layers.DepthwiseConv2D(kernel, padding="same")(x)

    def gelu(x):
        return ops.gelu(x, approximate=False)

    def apply(x):
        width = x.shape[-1]
        y = layers.BatchNormalization()(x)
        value = gelu(layers.Conv2D(width, 1)(y))
        near = alone(value, 5, 5)
        strips = [alone(alone(near, 1, size), size, 1) for size in (7, 11, 21)]
        share = layers.Conv2D(width, 1)(layers.Add()([near, *strips]))
        x = x + SoftDial()(y + layers.Conv2D(width, 1)(share * value))
        y = layers.Conv2D(ratio * width, 1)(layers.BatchNormalization()(x))
        return x + SoftDial()(layers.Conv2D(width, 1)(gelu(alone(y, 3, 3))))

    return apply`,
};
