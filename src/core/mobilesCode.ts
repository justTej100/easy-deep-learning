/** Python for the blocks in mobiles.ts. */
export const MOBILES_TORCH: Record<string, string> = {
  separable_unit: `
class SeparableUnit(nn.Module):
    """One filter per channel, then 1x1 filters to mix them, as in MobileNetV1."""

    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.look = conv_norm(inputs, inputs, 3, stride, groups=inputs)
        self.mix = conv_norm(inputs, outputs)

    def forward(self, x):
        return torch.relu(self.mix(torch.relu(self.look(x))))`,
  mobile_one: `
class MobileOneBlock(nn.Module):
    """Several copies of every filter while training. Afterwards they can be merged into one, as in MobileOne."""

    def __init__(self, inputs, outputs, copies, stride):
        super().__init__()
        look = [conv_norm(inputs, inputs, 3, stride, groups=inputs) for _ in range(copies)]
        look += [conv_norm(inputs, inputs, 1, stride, groups=inputs)]
        look += [nn.BatchNorm2d(inputs)] if stride == 1 else []
        mix = [conv_norm(inputs, outputs) for _ in range(copies)]
        mix += [nn.BatchNorm2d(inputs)] if inputs == outputs else []
        self.look, self.mix = nn.ModuleList(look), nn.ModuleList(mix)

    def forward(self, x):
        x = torch.relu(sum(branch(x) for branch in self.look))
        return torch.relu(sum(branch(x) for branch in self.mix))`,
  partial_conv: `
class PartialConvBlock(nn.Module):
    """Filter a part of the channels, then mix all of them, as in FasterNet."""

    def __init__(self, width, share, ratio):
        super().__init__()
        self.sizes = [width // share, width - width // share]
        self.look = nn.Conv2d(self.sizes[0], self.sizes[0], 3, padding=1, bias=False)
        self.mix = nn.Sequential(conv_norm(width, ratio * width), nn.GELU(), nn.Conv2d(ratio * width, width, 1, bias=False))

    def forward(self, x):
        part, rest = x.split(self.sizes, dim=1)
        return x + self.mix(torch.cat([self.look(part), rest], dim=1))`,
  repvit: `
class RepViTBlock(nn.Module):
    """Look around, then mix the channels, each in its own part, as in RepViT."""

    def __init__(self, inputs, outputs, stride, squeeze):
        super().__init__()
        self.same = stride == 1 and inputs == outputs
        self.look = conv_norm(inputs, inputs, 3, stride, groups=inputs)
        if self.same:  # two more branches, which can be merged into the filter after training
            self.dot, self.norm = nn.Conv2d(inputs, inputs, 1, groups=inputs), nn.BatchNorm2d(inputs)
        self.squeeze = SqueezeExcite(inputs, squeeze) if squeeze else nn.Identity()
        self.resize = nn.Identity() if self.same else conv_norm(inputs, outputs)
        self.mix = nn.Sequential(conv_norm(outputs, 2 * outputs), nn.GELU(), conv_norm(2 * outputs, outputs))
        nn.init.zeros_(self.mix[-1][1].weight)  # starts out changing nothing

    def forward(self, x):
        y = self.norm(self.look(x) + self.dot(x) + x) if self.same else self.look(x)
        x = self.resize(self.squeeze(y))
        return x + self.mix(x)`,
};

export const MOBILES_KERAS: Record<string, string> = {
  separable_unit: `
def separable_unit(outputs, stride):
    """One filter per channel, then 1x1 filters to mix them, as in MobileNetV1."""

    def apply(x):
        x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(x)
        x = layers.Activation("relu")(layers.BatchNormalization()(x))
        return conv_norm(outputs, act="relu")(x)

    return apply`,
  mobile_one: `
def mobile_one_block(outputs, copies, stride):
    """Several copies of every filter while training. Afterwards they can be merged into one, as in MobileOne."""

    def alone(size):
        return lambda x: layers.BatchNormalization()(layers.DepthwiseConv2D(size, strides=stride, padding="same", use_bias=False)(x))

    def apply(x):
        look = [alone(3)(x) for _ in range(copies)] + [alone(1)(x)]
        if stride == 1:
            look.append(layers.BatchNormalization()(x))
        x = layers.Activation("relu")(layers.Add()(look))
        mix = [conv_norm(outputs)(x) for _ in range(copies)]
        if x.shape[-1] == outputs:
            mix.append(layers.BatchNormalization()(x))
        return layers.Activation("relu")(layers.Add()(mix) if len(mix) > 1 else mix[0])

    return apply`,
  partial_conv: `
def partial_conv_block(share, ratio):
    """Filter a part of the channels, then mix all of them, as in FasterNet."""

    def apply(x):
        width, part = x.shape[-1], x.shape[-1] // share
        y = layers.Conv2D(part, 3, padding="same", use_bias=False)(x[..., :part])
        if part < width:
            y = layers.Concatenate()([y, x[..., part:]])
        y = conv_norm(ratio * width, act="gelu")(y)
        return layers.Add()([x, layers.Conv2D(width, 1, use_bias=False)(y)])

    return apply`,
  repvit: `
def repvit_block(outputs, stride, squeeze):
    """Look around, then mix the channels, each in its own part, as in RepViT."""

    def apply(x):
        y = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(x)
        y = layers.BatchNormalization()(y)
        same = stride == 1 and x.shape[-1] == outputs
        if same:  # two more branches, which can be merged into the filter after training
            y = layers.BatchNormalization()(layers.Add()([y, layers.DepthwiseConv2D(1)(x), x]))
        y = squeeze_excite(squeeze)(y) if squeeze else y
        x = y if same else conv_norm(outputs)(y)
        y = layers.Conv2D(outputs, 1, use_bias=False)(conv_norm(2 * outputs, act="gelu")(x))
        return layers.Add()([x, layers.BatchNormalization(gamma_initializer="zeros")(y)])  # starts out changing nothing

    return apply`,
};
