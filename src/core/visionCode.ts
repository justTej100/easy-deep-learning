/** Python for the vision blocks in vision.ts. Kept apart so the landing page does not have to download it. */

export const VISION_TORCH: Record<string, string> = {
  squeeze: `
class SqueezeExcite(nn.Module):
    """Turn whole channels up or down, based on the average of each."""

    def __init__(self, channels, small, act=nn.ReLU, gate=nn.Sigmoid):
        super().__init__()
        self.scale = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, small, 1), act(), nn.Conv2d(small, channels, 1), gate())

    def forward(self, x):
        return x * self.scale(x)


def conv_norm(inputs, outputs, kernel=1, stride=1, groups=1):
    """Convolution and batch norm."""
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, groups=groups, bias=False), nn.BatchNorm2d(outputs))`,
  cbam: `
class CBAM(nn.Module):
    """Turn channels up or down, then places."""

    def __init__(self, channels, small):
        super().__init__()
        self.ask = nn.Sequential(nn.Conv2d(channels, small, 1), nn.ReLU(), nn.Conv2d(small, channels, 1))
        self.where = conv_norm(2, 1, 7)

    def forward(self, x):
        x = x * torch.sigmoid(self.ask(x.mean((2, 3), keepdim=True)) + self.ask(x.amax((2, 3), keepdim=True)))
        seen = torch.cat([x.amax(1, keepdim=True), x.mean(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.where(seen))`,
  residual: `
class ResidualBlock(nn.Module):
    """Convolutions that learn a correction to their input, as in ResNet."""

    def __init__(self, inputs, outputs, stride, style, squeeze, narrow=4, groups=1, cbam=False):
        super().__init__()
        if style == "regnet":  # one width all the way, and the channel dials sit in the middle
            steps = [conv_norm(inputs, outputs), nn.ReLU(), conv_norm(outputs, outputs, 3, stride, groups), nn.ReLU()]
            steps += [SqueezeExcite(outputs, (inputs + 2) // 4)] if squeeze else []
            steps.append(conv_norm(outputs, outputs))
        elif style == "bottleneck":
            small = max(1, outputs // narrow)
            steps = [conv_norm(inputs, small), nn.ReLU(), conv_norm(small, small, 3, stride, groups), nn.ReLU(), conv_norm(small, outputs)]
        elif style == "preact":  # norm and ReLU come before each filter
            steps = [nn.BatchNorm2d(inputs), nn.ReLU(), nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)]
            steps += [nn.BatchNorm2d(outputs), nn.ReLU(), nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)]
        else:
            steps = [conv_norm(inputs, outputs, 3, stride), nn.ReLU(), conv_norm(outputs, outputs, 3)]
        if squeeze and style != "regnet":
            steps.append(SqueezeExcite(outputs, max(4, outputs // 16)))
        if cbam:
            steps.append(CBAM(outputs, max(1, outputs // 16)))
        self.steps = nn.Sequential(*steps)
        self.last = nn.Identity() if style == "preact" else nn.ReLU()
        if stride == 1 and inputs == outputs:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(inputs, outputs, 1, stride, bias=False) if style == "preact" else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        return self.last(self.steps(x) + self.shortcut(x))`,
  inverted: `
class InvertedResidual(nn.Module):
    """Widen, filter every channel on its own, narrow. The block of MobileNet and EfficientNet."""

    def __init__(self, inputs, outputs, expand, kernel, stride, act, squeeze, fused=False):
        super().__init__()
        wide = inputs * expand
        bend = {"relu6": nn.ReLU6, "relu": nn.ReLU, "hardswish": nn.Hardswish, "silu": nn.SiLU}[act]
        if fused:  # EfficientNetV2 widens and filters in one go
            wide = wide if expand > 1 else outputs
            steps = [conv_norm(inputs, wide, kernel, stride), bend()]
        else:
            steps = [conv_norm(inputs, wide), bend()] if expand > 1 else []
            steps += [conv_norm(wide, wide, kernel, stride, groups=wide), bend()]
        if squeeze and act == "silu":  # EfficientNet
            steps.append(SqueezeExcite(wide, max(1, inputs // 4), nn.SiLU))
        elif squeeze:  # MobileNetV3
            steps.append(SqueezeExcite(wide, max(1, wide // 4), nn.ReLU, nn.Hardsigmoid))
        if expand > 1 or not fused:
            steps.append(conv_norm(wide, outputs))
        self.steps = nn.Sequential(*steps)
        self.shortcut = stride == 1 and inputs == outputs

    def forward(self, x):
        return x + self.steps(x) if self.shortcut else self.steps(x)`,
  inception: `
class Inception(nn.Module):
    """Small, medium and large filters side by side, as in GoogLeNet."""

    def __init__(self, inputs, one, reduce3, three, reduce5, five, pool):
        super().__init__()
        self.paths = nn.ModuleList(
            [
                nn.Conv2d(inputs, one, 1),
                nn.Sequential(nn.Conv2d(inputs, reduce3, 1), nn.ReLU(), nn.Conv2d(reduce3, three, 3, padding=1)),
                nn.Sequential(nn.Conv2d(inputs, reduce5, 1), nn.ReLU(), nn.Conv2d(reduce5, five, 5, padding=2)),
                nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), nn.Conv2d(inputs, pool, 1)),
            ]
        )

    def forward(self, x):
        return torch.relu(torch.cat([path(x) for path in self.paths], dim=1))`,
  dense_block: `
class DenseBlock(nn.Module):
    """Every layer sees all earlier results, as in DenseNet."""

    def __init__(self, channels, depth, growth, shrink):
        super().__init__()

        def step(inputs, outputs, kernel):
            return [nn.BatchNorm2d(inputs), nn.ReLU(), nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False)]

        self.steps = nn.ModuleList()
        for _ in range(depth):
            self.steps.append(nn.Sequential(*step(channels, 4 * growth, 1), *step(4 * growth, growth, 3)))
            channels += growth
        self.shrink = nn.Sequential(*step(channels, channels // 2, 1), nn.AvgPool2d(2)) if shrink else nn.Identity()

    def forward(self, x):
        for step in self.steps:
            x = torch.cat([x, step(x)], dim=1)
        return self.shrink(x)`,
  convnext: `
class ConvNeXtBlock(nn.Module):
    """One large filter per channel, then a small dense network on every pixel."""

    def __init__(self, width, kernel, version):
        super().__init__()
        self.version = version
        self.filter = nn.Conv2d(width, width, kernel, padding=kernel // 2, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        if version == 1:
            self.scale = nn.Parameter(torch.full((width,), 1e-6))  # every block starts out doing almost nothing
        else:
            self.boost, self.shift = nn.Parameter(torch.zeros(4 * width)), nn.Parameter(torch.zeros(4 * width))

    def forward(self, x):
        y = nn.functional.gelu(self.up(self.norm(self.filter(x).permute(0, 2, 3, 1))))
        if self.version == 1:
            y = self.scale * self.down(y)
        else:  # channels compete: the loudest are boosted, the quiet ones fade
            loud = y.square().sum(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
            y = self.down(y + self.boost * y * loud / (loud.mean(dim=-1, keepdim=True) + 1e-6) + self.shift)
        return x + y.permute(0, 3, 1, 2)`,
  merge: `
class PatchMerge(nn.Module):
    """Join every 2x2 group of pixels into one."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.norm = nn.LayerNorm(inputs, eps=1e-6)
        self.join = nn.Conv2d(inputs, outputs, 2, stride=2)

    def forward(self, x):
        return self.join(self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))`,
  swin: `
class SwinBlock(nn.Module):
    """Attention inside small windows, then a small dense network."""

    def __init__(self, width, heads, window, shift, grid=False):
        super().__init__()
        self.heads, self.window, self.shift, self.grid = heads, window, window // 2 if shift else 0, grid
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.near = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))  # learned: how much each distance matters
        row, col = torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
        row, col = (t.flatten()[:, None] - t.flatten()[None, :] + window - 1 for t in (row, col))
        self.register_buffer("distance", row * (2 * window - 1) + col, persistent=False)

    def windows(self, x):
        batch, height, width, features = x.shape
        size = self.window
        if self.grid:  # pixels spread evenly over the picture instead of neighbors
            x = x.view(batch, size, height // size, size, width // size, features).permute(0, 2, 4, 1, 3, 5)
        else:
            x = x.view(batch, height // size, size, width // size, size, features).transpose(2, 3)
        return x.reshape(-1, size * size, features)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        batch, height, width, features = x.shape
        size, shift = self.window, self.shift
        y = self.norm1(x)
        mask = self.near[self.distance].permute(2, 0, 1).unsqueeze(0)
        if shift:  # slide the picture; pixels that wrapped around must not see their new neighbors
            y = torch.roll(y, (-shift, -shift), dims=(1, 2))
            row, col = ((torch.arange(n, device=x.device) >= n - size).int() + (torch.arange(n, device=x.device) >= n - shift).int() for n in (height, width))
            area = self.windows((row[:, None] * 3 + col[None, :]).view(1, height, width, 1)).squeeze(-1)
            apart = (area[:, None, :] != area[:, :, None]).unsqueeze(1)
            mask = (mask + torch.zeros_like(apart, dtype=x.dtype).masked_fill(apart, -100.0)).repeat(batch, 1, 1, 1)
        y = self.windows(y)
        q, k, v = (t.view(len(y), size * size, self.heads, -1).transpose(1, 2) for t in self.qkv(y).chunk(3, dim=-1))
        y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = self.out(y.transpose(1, 2).reshape(-1, size * size, features))
        y = y.view(batch, height // size, width // size, size, size, features)
        y = (y.permute(0, 3, 1, 4, 2, 5) if self.grid else y.transpose(2, 3)).reshape(batch, height, width, features)
        if shift:
            y = torch.roll(y, (shift, shift), dims=(1, 2))
        x = x + y
        return (x + self.dense(self.norm2(x))).permute(0, 3, 1, 2)`,
  mixer: `
class MixerBlock(nn.Module):
    """One dense network mixes the steps, a second one mixes the features."""

    def __init__(self, steps, width, tokens, channels):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.across_steps = nn.Sequential(nn.Linear(steps, tokens), nn.GELU(), nn.Linear(tokens, steps))
        self.across_features = nn.Sequential(nn.Linear(width, channels), nn.GELU(), nn.Linear(channels, width))

    def forward(self, x):
        x = x + self.across_steps(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.across_features(self.norm2(x))`,
  fire: `
class FireModule(nn.Module):
    """Squeeze the channels, then expand them with small and medium filters, as in SqueezeNet."""

    def __init__(self, inputs, squeeze, one, three):
        super().__init__()
        self.squeeze = nn.Conv2d(inputs, squeeze, 1)
        self.one, self.three = nn.Conv2d(squeeze, one, 1), nn.Conv2d(squeeze, three, 3, padding=1)

    def forward(self, x):
        x = torch.relu(self.squeeze(x))
        return torch.relu(torch.cat([self.one(x), self.three(x)], dim=1))`,
  xception: `
class XceptionBlock(nn.Module):
    """Depthwise convolutions in a row with a shortcut around them."""

    def __init__(self, inputs, outputs, depth, stride):
        super().__init__()
        steps = []
        for i in range(depth):
            size = outputs if i else inputs
            steps += [nn.ReLU(), nn.Conv2d(size, size, 3, padding=1, groups=size, bias=False), conv_norm(size, outputs)]
        if stride > 1:
            steps.append(nn.MaxPool2d(3, stride, padding=1))
        self.steps = nn.Sequential(*steps)
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        return self.steps(x) + self.shortcut(x)`,
  shuffle: `
class ShuffleUnit(nn.Module):
    """Work on half the channels, keep the rest, then shuffle, as in ShuffleNetV2."""

    def __init__(self, inputs, outputs, stride):
        super().__init__()
        half = outputs // 2
        self.split = stride == 1 and inputs == outputs
        start = half if self.split else inputs
        self.work = nn.Sequential(conv_norm(start, half), nn.ReLU(), conv_norm(half, half, 3, stride, half), conv_norm(half, half), nn.ReLU())
        self.rest = nn.Identity() if self.split else nn.Sequential(conv_norm(inputs, inputs, 3, stride, inputs), conv_norm(inputs, half), nn.ReLU())

    def forward(self, x):
        keep, x = x.chunk(2, dim=1) if self.split else (x, x)
        return torch.stack([self.rest(keep), self.work(x)], dim=2).flatten(1, 2)  # one channel from each, in turn`,
  conv_mixer: `
class ConvMixerBlock(nn.Module):
    """One large filter per channel with a shortcut, then mix the channels."""

    def __init__(self, width, kernel):
        super().__init__()
        self.space = nn.Sequential(nn.Conv2d(width, width, kernel, padding="same", groups=width), nn.GELU(), nn.BatchNorm2d(width))
        self.channels = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.BatchNorm2d(width))

    def forward(self, x):
        return self.channels(x + self.space(x))`,
  pool_former: `
class PoolFormerBlock(nn.Module):
    """A transformer block with average pooling in place of attention."""

    def __init__(self, width, ratio):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(1, width), nn.GroupNorm(1, width)
        self.pool = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
        self.dense = nn.Sequential(nn.Conv2d(width, ratio * width, 1), nn.GELU(), nn.Conv2d(ratio * width, width, 1))
        self.scale1, self.scale2 = (nn.Parameter(torch.full((width, 1, 1), 1e-5)) for _ in range(2))

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.scale1 * (self.pool(y) - y)
        return x + self.scale2 * self.dense(self.norm2(x))`,
  csp_attention: `
class CSPAttention(nn.Module):
    """Half the channels let every spot look at every other spot; the rest pass by."""

    def __init__(self, channels, heads, depth):
        super().__init__()
        half = channels // 2
        self.heads, self.key = heads, half // heads // 2
        self.split, self.join = conv_block(channels, 2 * half), conv_block(2 * half, channels)
        self.ask = nn.ModuleList(conv_norm(half, half + 2 * heads * self.key) for _ in range(depth))
        self.place = nn.ModuleList(conv_norm(half, half, 3, groups=half) for _ in range(depth))  # tells spots where they are
        self.out = nn.ModuleList(conv_norm(half, half) for _ in range(depth))
        self.dense = nn.ModuleList(nn.Sequential(conv_block(half, 2 * half), conv_norm(2 * half, half)) for _ in range(depth))

    def look(self, x, ask, place, out):
        batch, channels, height, width = x.shape
        keys = self.heads * self.key
        q, k, v = ask(x).split([keys, keys, channels], dim=1)
        q, k, values = (t.reshape(batch, self.heads, -1, height * width).transpose(-1, -2) for t in (q, k, v))
        found = nn.functional.scaled_dot_product_attention(q, k, values)
        return out(found.transpose(-1, -2).reshape(batch, channels, height, width) + place(v))

    def forward(self, x):
        keep, x = self.split(x).chunk(2, dim=1)
        for ask, place, out, dense in zip(self.ask, self.place, self.out, self.dense):
            x = x + self.look(x, ask, place, out)
            x = x + dense(x)
        return self.join(torch.cat([keep, x], dim=1))`,
  ghost: `
class Ghost(nn.Module):
    """Make half of the channels normally and derive the rest from them."""

    def __init__(self, inputs, outputs, act):
        super().__init__()
        half = (outputs + 1) // 2
        self.outputs = outputs
        self.main = nn.Sequential(conv_norm(inputs, half), act())
        self.copies = nn.Sequential(conv_norm(half, half, 3, groups=half), act())

    def forward(self, x):
        x = self.main(x)
        return torch.cat([x, self.copies(x)], dim=1)[:, : self.outputs]


class GhostUnit(nn.Module):
    """Two ghost layers with a shortcut, as in GhostNet."""

    def __init__(self, inputs, outputs, inner, kernel, stride, squeeze):
        super().__init__()
        steps = [Ghost(inputs, inner, nn.ReLU)]
        if stride > 1:
            steps.append(conv_norm(inner, inner, kernel, stride, inner))
        if squeeze:
            steps.append(SqueezeExcite(inner, squeeze, nn.ReLU, nn.Hardsigmoid))
        self.steps = nn.Sequential(*steps, Ghost(inner, outputs, nn.Identity))
        same = stride == 1 and inputs == outputs
        self.shortcut = nn.Identity() if same else nn.Sequential(conv_norm(inputs, inputs, kernel, stride, inputs), conv_norm(inputs, outputs))

    def forward(self, x):
        return self.steps(x) + self.shortcut(x)`,
  repvgg: `
class RepVGGBlock(nn.Module):
    """Three branches while training. Afterwards they can be merged into a single 3x3 filter."""

    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.large, self.small = conv_norm(inputs, outputs, 3, stride), conv_norm(inputs, outputs, 1, stride)
        self.same = nn.BatchNorm2d(inputs) if stride == 1 and inputs == outputs else None

    def forward(self, x):
        y = self.large(x) + self.small(x)
        return torch.relu(y if self.same is None else y + self.same(x))`,
  focal: `
class FocalBlock(nn.Module):
    """Gather the surroundings in growing circles; every pixel picks how much of each to use."""

    def __init__(self, width, levels):
        super().__init__()
        self.sizes = [width, width, levels + 1]
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.split = nn.Linear(width, sum(self.sizes))
        self.circles = nn.ModuleList(nn.Conv2d(width, width, 3 + 2 * i, padding=1 + i, groups=width, bias=False) for i in range(levels))
        self.mix, self.out = nn.Linear(width, width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def look_around(self, x):
        ask, near, share = self.split(x).split(self.sizes, dim=-1)
        near, share, seen = near.permute(0, 3, 1, 2), share.unbind(-1), 0
        for circle, part in zip(self.circles, share):
            near = nn.functional.gelu(circle(near))
            seen = seen + near * part.unsqueeze(1)
        whole = nn.functional.gelu(near.mean((2, 3), keepdim=True))
        seen = seen + whole * share[-1].unsqueeze(1)
        return self.out(ask * self.mix(seen.permute(0, 2, 3, 1)))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = x + self.look_around(self.norm1(x))
        return (x + self.dense(self.norm2(x))).permute(0, 3, 1, 2)`,
  naf: `
def halves(x):
    """Multiply one half of the channels by the other. This stands in for an activation."""
    a, b = x.chunk(2, dim=1)
    return a * b


class NAFBlock(nn.Module):
    """Repair pictures without any activation function, as in NAFNet."""

    def __init__(self, width):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.wide = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width))
        self.volume, self.out1 = nn.Conv2d(width, width, 1), nn.Conv2d(width, width, 1)
        self.dense, self.out2 = nn.Conv2d(width, 2 * width, 1), nn.Conv2d(width, width, 1)
        self.scale1, self.scale2 = (nn.Parameter(torch.zeros(width, 1, 1)) for _ in range(2))  # starts by changing nothing

    def forward(self, x):
        y = halves(self.wide(self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)))
        x = x + self.scale1 * self.out1(y * self.volume(y.mean((2, 3), keepdim=True)))
        y = halves(self.dense(self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)))
        return x + self.scale2 * self.out2(y)`,
  star: `
class StarBlock(nn.Module):
    """Widen twice and multiply the results, as in StarNet."""

    def __init__(self, width, ratio):
        super().__init__()
        self.look = nn.Sequential(nn.Conv2d(width, width, 7, padding=3, groups=width), nn.BatchNorm2d(width))
        self.one, self.two = nn.Conv2d(width, ratio * width, 1), nn.Conv2d(width, ratio * width, 1)
        self.out = nn.Sequential(nn.Conv2d(ratio * width, width, 1), nn.BatchNorm2d(width), nn.Conv2d(width, width, 7, padding=3, groups=width))

    def forward(self, x):
        y = self.look(x)
        return x + self.out(nn.functional.relu6(self.one(y)) * self.two(y))`,
};

export const VISION_KERAS: Record<string, string> = {
  squeeze: `
def squeeze_excite(small, act="relu", gate="sigmoid"):
    """Turn whole channels up or down, based on the average of each."""

    def apply(x):
        scale = layers.GlobalAveragePooling2D(keepdims=True)(x)
        scale = layers.Conv2D(x.shape[-1], 1, activation=gate)(layers.Conv2D(small, 1, activation=act)(scale))
        return layers.Multiply()([x, scale])

    return apply


def conv_norm(outputs, kernel=1, stride=1, act=None, groups=1):
    """Convolution, batch norm and an optional activation."""

    def apply(x):
        x = layers.Conv2D(outputs, kernel, strides=stride, padding="same", groups=groups, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        return layers.Activation(act)(x) if act else x

    return apply`,
  cbam: `
def channel_and_place(small):
    """Turn channels up or down, then places (CBAM)."""

    def apply(x):
        narrow, widen = layers.Dense(small, activation="relu"), layers.Dense(x.shape[-1])
        average, peak = (widen(narrow(f(x, axis=(1, 2), keepdims=True))) for f in (ops.mean, ops.max))
        x = x * ops.sigmoid(average + peak)
        seen = ops.concatenate([ops.max(x, axis=-1, keepdims=True), ops.mean(x, axis=-1, keepdims=True)], axis=-1)
        return x * conv_norm(1, 7, act="sigmoid")(seen)

    return apply`,
  residual: `
def residual_block(outputs, stride, style, squeeze, narrow=4, groups=1, cbam=False):
    """Convolutions that learn a correction to their input, as in ResNet."""

    def apply(x):
        if style == "regnet":  # one width all the way, and the channel dials sit in the middle
            y = conv_norm(outputs, 3, stride, "relu", groups)(conv_norm(outputs, act="relu")(x))
            y = squeeze_excite((x.shape[-1] + 2) // 4)(y) if squeeze else y
            y = conv_norm(outputs)(y)
        elif style == "bottleneck":
            small = max(1, outputs // narrow)
            y = conv_norm(small, 3, stride, "relu", groups)(conv_norm(small, act="relu")(x))
            y = conv_norm(outputs)(y)
        elif style == "preact":  # norm and ReLU come before each filter
            y = x
            for step in (stride, 1):
                y = layers.Activation("relu")(layers.BatchNormalization()(y))
                y = layers.Conv2D(outputs, 3, strides=step, padding="same", use_bias=False)(y)
        else:
            y = conv_norm(outputs, 3)(conv_norm(outputs, 3, stride, "relu")(x))
        if squeeze and style != "regnet":
            y = squeeze_excite(max(4, outputs // 16))(y)
        if cbam:
            y = channel_and_place(max(1, outputs // 16))(y)
        if stride != 1 or x.shape[-1] != outputs:
            x = layers.Conv2D(outputs, 1, strides=stride, use_bias=False)(x) if style == "preact" else conv_norm(outputs, 1, stride)(x)
        y = layers.Add()([x, y])
        return y if style == "preact" else layers.Activation("relu")(y)

    return apply`,
  inverted: `
def inverted_residual(outputs, expand, kernel, stride, act, squeeze, fused=False):
    """Widen, filter every channel on its own, narrow. The block of MobileNet and EfficientNet."""
    bend = {"hardswish": "hard_swish"}.get(act, act)

    def apply(x):
        inputs = x.shape[-1]
        wide = inputs * expand
        if fused:  # EfficientNetV2 widens and filters in one go
            wide = wide if expand > 1 else outputs
            y = conv_norm(wide, kernel, stride, bend)(x)
        else:
            y = conv_norm(wide, act=bend)(x) if expand > 1 else x
            y = layers.DepthwiseConv2D(kernel, strides=stride, padding="same", use_bias=False)(y)
            y = layers.Activation(bend)(layers.BatchNormalization()(y))
        if squeeze and act == "silu":  # EfficientNet
            y = squeeze_excite(max(1, inputs // 4), "silu")(y)
        elif squeeze:  # MobileNetV3
            y = squeeze_excite(max(1, wide // 4), "relu", "hard_sigmoid")(y)
        if expand > 1 or not fused:
            y = conv_norm(outputs)(y)
        return layers.Add()([x, y]) if stride == 1 and inputs == outputs else y

    return apply`,
  inception: `
def inception(one, reduce3, three, reduce5, five, pool):
    """Small, medium and large filters side by side, as in GoogLeNet."""

    def conv(filters, kernel):
        return layers.Conv2D(filters, kernel, padding="same", activation="relu")

    def apply(x):
        paths = [
            conv(one, 1)(x),
            conv(three, 3)(conv(reduce3, 1)(x)),
            conv(five, 5)(conv(reduce5, 1)(x)),
            conv(pool, 1)(layers.MaxPooling2D(3, strides=1, padding="same")(x)),
        ]
        return layers.Concatenate()(paths)

    return apply`,
  dense_block: `
def dense_block(depth, growth, shrink):
    """Every layer sees all earlier results, as in DenseNet."""

    def step(x, outputs, kernel):
        x = layers.Activation("relu")(layers.BatchNormalization()(x))
        return layers.Conv2D(outputs, kernel, padding="same", use_bias=False)(x)

    def apply(x):
        for _ in range(depth):
            x = layers.Concatenate()([x, step(step(x, 4 * growth, 1), growth, 3)])
        return layers.AveragePooling2D(2)(step(x, x.shape[-1] // 2, 1)) if shrink else x

    return apply`,
  convnext: `
@keras.saving.register_keras_serializable()
class Scale(layers.Layer):
    """One learned volume per channel, starting almost silent."""

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(1e-6))

    def call(self, x):
        return x * self.scale


@keras.saving.register_keras_serializable()
class Compete(layers.Layer):
    """Channels compete: the loudest are boosted, the quiet ones fade."""

    def build(self, shape):
        self.boost = self.add_weight(shape=(shape[-1],), initializer="zeros")
        self.shift = self.add_weight(shape=(shape[-1],), initializer="zeros")

    def call(self, x):
        loud = ops.sqrt(ops.sum(ops.square(x), axis=(1, 2), keepdims=True) + 1e-12)
        return x + self.boost * x * loud / (ops.mean(loud, axis=-1, keepdims=True) + 1e-6) + self.shift


def convnext_block(kernel, version):
    """One large filter per channel, then a small dense network on every pixel."""

    def apply(x):
        width = x.shape[-1]
        y = layers.DepthwiseConv2D(kernel, padding="same")(x)
        y = layers.Dense(4 * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(y))
        y = Scale()(layers.Dense(width)(y)) if version == 1 else layers.Dense(width)(Compete()(y))
        return layers.Add()([x, y])

    return apply`,
  merge: `
def patch_merge(outputs):
    """Join every 2x2 group of pixels into one."""

    def apply(x):
        return layers.Conv2D(outputs, 2, strides=2)(layers.LayerNormalization(epsilon=1e-6)(x))

    return apply`,
  swin: `
@keras.saving.register_keras_serializable()
class SwinBlock(layers.Layer):
    """Attention inside small windows, then a small dense network."""

    def __init__(self, heads, window, shift, grid=False, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.window, self.shift, self.grid = heads, window, window // 2 if shift else 0, grid

    def build(self, shape):
        _, height, width, features = shape
        size, shift = self.window, self.shift
        self.norm1, self.norm2 = layers.LayerNormalization(epsilon=1e-5), layers.LayerNormalization(epsilon=1e-5)
        self.qkv, self.out = layers.Dense(3 * features), layers.Dense(features)
        self.up, self.down = layers.Dense(4 * features, activation="gelu"), layers.Dense(features)
        for layer in (self.norm1, self.norm2, self.qkv, self.out, self.up):
            layer.build((None, height, width, features))
        self.down.build((None, height, width, 4 * features))
        # learned: how much each distance matters
        self.near = self.add_weight(shape=((2 * size - 1) ** 2, self.heads), initializer="zeros")
        row, col = (t.reshape(-1) for t in np.meshgrid(np.arange(size), np.arange(size), indexing="ij"))
        self.distance = (row[:, None] - row + size - 1) * (2 * size - 1) + col[:, None] - col + size - 1
        # pixels that wrapped around must not see their new neighbors
        row, col = ((np.arange(n) >= n - size).astype(int) + (np.arange(n) >= n - shift) for n in (height, width))
        area = (row[:, None] * 3 + col).reshape(height // size, size, width // size, size)
        area = area.transpose(0, 2, 1, 3).reshape(-1, size * size)
        self.apart = -100.0 * (area[:, None, :] != area[:, :, None])[None, :, None].astype("float32") if shift else None

    def call(self, x):
        _, height, width, features = x.shape
        size, shift = self.window, self.shift
        rows, cols = height // size, width // size
        y = self.norm1(x)
        if shift:
            y = ops.roll(y, (-shift, -shift), axis=(1, 2))
        if self.grid:  # pixels spread evenly over the picture instead of neighbors
            y = ops.transpose(ops.reshape(y, (-1, size, rows, size, cols, features)), (0, 2, 4, 1, 3, 5))
        else:
            y = ops.transpose(ops.reshape(y, (-1, rows, size, cols, size, features)), (0, 1, 3, 2, 4, 5))
        y = ops.reshape(self.qkv(y), (-1, rows * cols, size * size, 3, self.heads, features // self.heads))
        q, k, v = (ops.transpose(y[:, :, :, i], (0, 1, 3, 2, 4)) for i in range(3))
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 2, 4, 3))) / (features // self.heads) ** 0.5
        scores = scores + ops.transpose(ops.take(self.near, self.distance, axis=0), (2, 0, 1))
        if shift:
            scores = scores + self.apart
        y = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 1, 3, 2, 4))
        y = self.out(ops.reshape(y, (-1, rows, cols, size, size, features)))
        y = ops.transpose(y, (0, 3, 1, 4, 2, 5) if self.grid else (0, 1, 3, 2, 4, 5))
        y = ops.reshape(y, (-1, height, width, features))
        if shift:
            y = ops.roll(y, (shift, shift), axis=(1, 2))
        x = x + y
        return x + self.down(self.up(self.norm2(x)))`,
  local_norm: `
def local_response_norm(x, size=5, alpha=1e-4, beta=0.75, k=2.0):
    """Quiet a channel when its neighbors are loud at the same spot, as in AlexNet."""
    channels = x.shape[-1]
    squares = ops.pad(ops.square(x), ((0, 0), (0, 0), (0, 0), (size // 2, size // 2)))
    nearby = sum(squares[..., i : i + channels] for i in range(size))
    return x / (k + alpha * nearby) ** beta`,
  noise: `
@keras.saving.register_keras_serializable()
class Noise(layers.Layer):
    """Adds random grain, also when testing."""

    def __init__(self, amount, **kwargs):
        super().__init__(**kwargs)
        self.amount = amount
        self.seed = keras.random.SeedGenerator()

    def call(self, x):
        return x + self.amount * keras.random.normal(ops.shape(x), seed=self.seed)`,
  mixer: `
def mixer_block(steps, width, tokens, channels):
    """One dense network mixes the steps, a second one mixes the features."""

    def apply(x):
        y = layers.Permute((2, 1))(layers.LayerNormalization(epsilon=1e-5)(x))
        y = layers.Dense(steps)(layers.Dense(tokens, activation="gelu")(y))
        x = layers.Add()([x, layers.Permute((2, 1))(y)])
        y = layers.Dense(channels, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Add()([x, layers.Dense(width)(y)])

    return apply`,
  fire: `
def fire_module(squeeze, one, three):
    """Squeeze the channels, then expand them with small and medium filters, as in SqueezeNet."""

    def apply(x):
        x = layers.Conv2D(squeeze, 1, activation="relu")(x)
        paths = [layers.Conv2D(one, 1, activation="relu")(x), layers.Conv2D(three, 3, padding="same", activation="relu")(x)]
        return layers.Concatenate()(paths)

    return apply`,
  xception: `
def xception_block(outputs, depth, stride):
    """Depthwise convolutions in a row with a shortcut around them."""

    def apply(x):
        y = x
        for _ in range(depth):
            y = layers.SeparableConv2D(outputs, 3, padding="same", use_bias=False)(layers.Activation("relu")(y))
            y = layers.BatchNormalization()(y)
        if stride > 1:
            y = layers.MaxPooling2D(3, strides=stride, padding="same")(y)
        if stride != 1 or x.shape[-1] != outputs:
            x = conv_norm(outputs, 1, stride)(x)
        return layers.Add()([x, y])

    return apply`,
  shuffle: `
def shuffle_unit(outputs, stride):
    """Work on half the channels, keep the rest, then shuffle, as in ShuffleNetV2."""
    half = outputs // 2

    def depthwise(x):
        return layers.BatchNormalization()(layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(x))

    def apply(x):
        if stride == 1 and x.shape[-1] == outputs:
            keep, x = x[..., :half], x[..., half:]
        else:
            keep = conv_norm(half, act="relu")(depthwise(x))
        x = conv_norm(half, act="relu")(depthwise(conv_norm(half, act="relu")(x)))
        _, height, width, _ = x.shape
        return ops.reshape(ops.stack([keep, x], axis=-1), (-1, height, width, outputs))  # one channel from each, in turn

    return apply`,
  conv_mixer: `
def conv_mixer_block(kernel):
    """One large filter per channel with a shortcut, then mix the channels."""

    def apply(x):
        y = layers.DepthwiseConv2D(kernel, padding="same", activation="gelu")(x)
        x = layers.Add()([x, layers.BatchNormalization()(y)])
        return layers.BatchNormalization()(layers.Conv2D(x.shape[-1], 1, activation="gelu")(x))

    return apply`,
  pool_former: `
@keras.saving.register_keras_serializable()
class Quiet(layers.Layer):
    """One learned volume per channel, starting almost silent."""

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(1e-5))

    def call(self, x):
        return x * self.scale


def pool_former_block(ratio):
    """A transformer block with average pooling in place of attention."""

    def apply(x):
        width = x.shape[-1]
        y = layers.GroupNormalization(1, epsilon=1e-5)(x)
        y = layers.Subtract()([layers.AveragePooling2D(3, strides=1, padding="same")(y), y])
        x = layers.Add()([x, Quiet()(y)])
        y = layers.Conv2D(ratio * width, 1, activation="gelu")(layers.GroupNormalization(1, epsilon=1e-5)(x))
        return layers.Add()([x, Quiet()(layers.Conv2D(width, 1)(y))])

    return apply`,
  csp_attention: `
def csp_attention(heads, depth):
    """Half the channels let every spot look at every other spot; the rest pass by."""

    def look(x):
        _, height, width, channels = x.shape
        key = channels // heads // 2

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, height * width, heads, t.shape[-1] // heads)), (0, 2, 1, 3))

        q, k, v = ops.split(conv_norm(channels + 2 * heads * key)(x), [heads * key, 2 * heads * key], axis=-1)
        share = ops.softmax(ops.matmul(split(q), ops.transpose(split(k), (0, 1, 3, 2))) / key**0.5)
        found = ops.reshape(ops.transpose(ops.matmul(share, split(v)), (0, 2, 1, 3)), (-1, height, width, channels))
        place = layers.BatchNormalization()(layers.DepthwiseConv2D(3, padding="same", use_bias=False)(v))  # tells spots where they are
        return conv_norm(channels)(found + place)

    def apply(x):
        channels, half = x.shape[-1], x.shape[-1] // 2
        x = conv_block(2 * half)(x)
        keep, x = x[..., :half], x[..., half:]
        for _ in range(depth):
            x = layers.Add()([x, look(x)])
            x = layers.Add()([x, conv_norm(half)(conv_block(2 * half)(x))])
        return conv_block(channels)(layers.Concatenate()([keep, x]))

    return apply`,
  ghost: `
def ghost(outputs, act=None):
    """Make half of the channels normally and derive the rest from them."""

    def apply(x):
        x = conv_norm((outputs + 1) // 2, act=act)(x)
        copies = layers.BatchNormalization()(layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x))
        copies = layers.Activation(act)(copies) if act else copies
        return layers.Concatenate()([x, copies])[..., :outputs]

    return apply


def ghost_unit(outputs, inner, kernel, stride, squeeze):
    """Two ghost layers with a shortcut, as in GhostNet."""

    def alone(x):
        return layers.BatchNormalization()(layers.DepthwiseConv2D(kernel, strides=stride, padding="same", use_bias=False)(x))

    def apply(x):
        y = ghost(inner, "relu")(x)
        y = alone(y) if stride > 1 else y
        y = squeeze_excite(squeeze, "relu", "hard_sigmoid")(y) if squeeze else y
        y = ghost(outputs)(y)
        return layers.Add()([y, x if stride == 1 and x.shape[-1] == outputs else conv_norm(outputs)(alone(x))])

    return apply`,
  repvgg: `
def repvgg_block(outputs, stride):
    """Three branches while training. Afterwards they can be merged into a single 3x3 filter."""

    def apply(x):
        branches = [conv_norm(outputs, 3, stride)(x), conv_norm(outputs, 1, stride)(x)]
        if stride == 1 and x.shape[-1] == outputs:
            branches.append(layers.BatchNormalization()(x))
        return layers.Activation("relu")(layers.Add()(branches))

    return apply`,
  focal: `
def focal_block(levels):
    """Gather the surroundings in growing circles; every pixel picks how much of each to use."""

    def apply(x):
        width = x.shape[-1]
        y = layers.Dense(2 * width + levels + 1)(layers.LayerNormalization(epsilon=1e-5)(x))
        ask, near, share = ops.split(y, [width, 2 * width], axis=-1)
        seen = 0
        for i in range(levels):
            near = layers.DepthwiseConv2D(3 + 2 * i, padding="same", use_bias=False, activation="gelu")(near)
            seen = seen + near * share[..., i : i + 1]
        whole = ops.gelu(ops.mean(near, axis=(1, 2), keepdims=True), approximate=False)
        seen = seen + whole * share[..., levels:]
        x = x + layers.Dense(width)(ask * layers.Dense(width)(seen))
        y = layers.Dense(4 * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return x + layers.Dense(width)(y)

    return apply`,
  naf: `
@keras.saving.register_keras_serializable()
class Volume(layers.Layer):
    """One learned volume per channel, starting at zero."""

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer="zeros")

    def call(self, x):
        return x * self.scale


def naf_block():
    """Repair pictures without any activation function, as in NAFNet."""

    def halves(x):  # multiply one half of the channels by the other
        a, b = ops.split(x, 2, axis=-1)
        return a * b

    def apply(x):
        width = x.shape[-1]
        y = layers.Dense(2 * width)(layers.LayerNormalization(epsilon=1e-6)(x))
        y = halves(layers.DepthwiseConv2D(3, padding="same")(y))
        y = y * layers.Dense(width)(layers.GlobalAveragePooling2D(keepdims=True)(y))
        x = x + Volume()(layers.Dense(width)(y))
        y = halves(layers.Dense(2 * width)(layers.LayerNormalization(epsilon=1e-6)(x)))
        return x + Volume()(layers.Dense(width)(y))

    return apply`,
  star: `
def star_block(ratio):
    """Widen twice and multiply the results, as in StarNet."""

    def apply(x):
        width = x.shape[-1]
        y = layers.BatchNormalization()(layers.DepthwiseConv2D(7, padding="same")(x))
        y = layers.Dense(ratio * width, activation="relu6")(y) * layers.Dense(ratio * width)(y)
        y = layers.BatchNormalization()(layers.Dense(width)(y))
        return x + layers.DepthwiseConv2D(7, padding="same")(y)

    return apply`,
  pixel_shuffle: `
def pixel_shuffle(x, scale):
    """Lay channels out next to each other as pixels."""
    _, height, width, channels = x.shape
    x = ops.reshape(x, (-1, height, width, channels // scale**2, scale, scale))
    return ops.reshape(ops.transpose(x, (0, 1, 4, 2, 5, 3)), (-1, height * scale, width * scale, channels // scale**2))`,
};
