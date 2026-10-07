/** Python for the blocks in dynamic.ts. */
export const DYNAMIC_TORCH: Record<string, string> = {
  involution: `
class Involution(nn.Module):
    """Every pixel makes its own filter and uses it on the pixels around it."""

    def __init__(self, width, kernel, group, stride=1):
        super().__init__()
        self.kernel, self.group, self.stride = kernel, group, stride
        small = max(1, width // 4)
        shrink = nn.AvgPool2d(stride, stride, ceil_mode=True) if stride > 1 else nn.Identity()
        self.make = nn.Sequential(shrink, conv_norm(width, small), nn.ReLU(), nn.Conv2d(small, kernel**2 * (width // group), 1))

    def forward(self, x):
        filters = self.make(x)
        size = filters.shape[2:]
        filters = filters.unflatten(1, (-1, 1, self.kernel**2))
        near = nn.functional.unfold(x, self.kernel, padding=self.kernel // 2, stride=self.stride)
        near = near.view(len(x), -1, self.group, self.kernel**2, *size)
        return (filters * near).sum(3).flatten(1, 2)`,
  rednet: `
class RedNetBlock(nn.Module):
    """The bottleneck of ResNet with an involution in the middle, as in RedNet."""

    def __init__(self, inputs, outputs, stride, kernel, group):
        super().__init__()
        width = max(1, outputs // 4)
        self.start = nn.Sequential(conv_norm(inputs, width), nn.ReLU())
        self.look = nn.Sequential(Involution(width, kernel, group, stride), nn.BatchNorm2d(width), nn.ReLU())
        self.end = conv_norm(width, outputs)
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        return torch.relu(self.end(self.look(self.start(x))) + self.shortcut(x))`,
  split_attention: `
class SplitAttentionBlock(nn.Module):
    """A bottleneck with several 3x3 paths; every channel picks how much of each to use, as in ResNeSt."""

    def __init__(self, inputs, outputs, stride, paths, small):
        super().__init__()
        self.paths, width = paths, max(1, outputs // 4)
        self.start = nn.Sequential(conv_norm(inputs, width), nn.ReLU())
        self.filters = nn.Sequential(conv_norm(width, width * paths, 3, groups=paths), nn.ReLU())
        self.choose = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, small, 1), nn.BatchNorm2d(small), nn.ReLU(), nn.Conv2d(small, width * paths, 1))
        self.shrink = nn.AvgPool2d(3, stride, padding=1) if stride > 1 else nn.Identity()
        self.end = conv_norm(width, outputs)
        self.shortcut = nn.Identity()
        if stride > 1 or inputs != outputs:
            self.shortcut = nn.Sequential(nn.AvgPool2d(stride, stride, ceil_mode=True), conv_norm(inputs, outputs))

    def forward(self, x):
        seen = self.filters(self.start(x)).unflatten(1, (self.paths, -1))
        share = self.choose(seen.sum(1)).unflatten(1, (self.paths, -1)).softmax(1)
        y = self.shrink((seen * share).sum(1))
        return torch.relu(self.end(y) + self.shortcut(x))`,
  omni: `
class OmniConv(nn.Module):
    """A 3x3 convolution adjusted for every picture in four ways (ODConv)."""

    def __init__(self, inputs, outputs, stride, banks):
        super().__init__()
        self.stride, small = stride, max(16, inputs // 16)
        self.weight = nn.Parameter(torch.randn(banks, outputs, inputs, 3, 3) * (2 / (9 * inputs)) ** 0.5)
        self.read = nn.Sequential(nn.AdaptiveAvgPool2d(1), conv_norm(inputs, small), nn.ReLU(), nn.Flatten())
        self.channel, self.place, self.filter = nn.Linear(small, inputs), nn.Linear(small, 9), nn.Linear(small, outputs)
        self.bank = nn.Linear(small, banks) if banks > 1 else None

    def forward(self, x):
        seen = self.read(x)
        x = x * torch.sigmoid(self.channel(seen))[:, :, None, None]
        share = x.new_ones(len(x), 1) if self.bank is None else self.bank(seen).softmax(1)
        weight = torch.einsum("bn,noihw->boihw", share, self.weight) * torch.sigmoid(self.place(seen)).view(-1, 1, 1, 3, 3)
        # one group per picture, so each gets its own filters
        y = nn.functional.conv2d(x.flatten(0, 1)[None], weight.flatten(0, 1), stride=self.stride, padding=1, groups=len(x))
        return y[0].unflatten(0, (len(x), -1)) * torch.sigmoid(self.filter(seen))[:, :, None, None]


class OmniBlock(nn.Module):
    """The basic block of ResNet with two ODConv layers."""

    def __init__(self, inputs, outputs, stride, banks):
        super().__init__()
        self.steps = nn.Sequential(OmniConv(inputs, outputs, stride, banks), nn.BatchNorm2d(outputs), nn.ReLU(), OmniConv(outputs, outputs, 1, banks), nn.BatchNorm2d(outputs))
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else conv_norm(inputs, outputs, 1, stride)

    def forward(self, x):
        return torch.relu(self.steps(x) + self.shortcut(x))`,
  deformable: `
class DeformableLook(nn.Module):
    """Every pixel looks at 9 places, moves them where it wants, and weighs them (DCNv3)."""

    def __init__(self, width, groups):
        super().__init__()
        self.groups = groups
        self.near, self.norm = nn.Conv2d(width, width, 3, padding=1, groups=width), nn.LayerNorm(width, eps=1e-6)
        self.move, self.weigh = nn.Linear(width, groups * 18), nn.Linear(width, groups * 9)
        self.start, self.end = nn.Linear(width, width), nn.Linear(width, width)
        for layer in (self.move, self.weigh):  # starts as a plain 3x3 square
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        square = [(col, row) for row in (-1.0, 0.0, 1.0) for col in (-1.0, 0.0, 1.0)]
        self.register_buffer("square", torch.tensor(square), persistent=False)

    def forward(self, x):
        batch, height, width, _ = x.shape
        seen = nn.functional.gelu(self.norm(self.near(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)))
        rows, cols = torch.meshgrid(torch.arange(height, device=x.device), torch.arange(width, device=x.device), indexing="ij")
        places = torch.stack([cols, rows], dim=-1)[:, :, None, None] + self.square + self.move(seen).view(batch, height, width, self.groups, 9, 2)
        places = (2 * places + 1) / places.new_tensor([width, height]) - 1  # from -1 to 1
        places = places.permute(0, 3, 1, 2, 4, 5).reshape(-1, height, width * 9, 2)
        maps = self.start(x).permute(0, 3, 1, 2).reshape(batch * self.groups, -1, height, width)
        found = nn.functional.grid_sample(maps, places, align_corners=False).view(batch, self.groups, -1, height, width, 9)
        share = self.weigh(seen).view(batch, height, width, self.groups, 9).softmax(-1).permute(0, 3, 1, 2, 4)
        return self.end((found * share[:, :, None]).sum(-1).flatten(1, 2).permute(0, 2, 3, 1))


class DeformableBlock(nn.Module):
    """A deformable convolution and a small dense network, as in InternImage."""

    def __init__(self, width, groups, ratio):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.look = DeformableLook(width, groups)
        self.dense = nn.Sequential(nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width))
        self.gain1, self.gain2 = nn.Parameter(torch.ones(width)), nn.Parameter(torch.ones(width))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = x + self.gain1 * self.look(self.norm1(x))
        x = x + self.gain2 * self.dense(self.norm2(x))
        return x.permute(0, 3, 1, 2)`,
};

const AROUND = (name: string) => `
def ${name}(x, kernel, stride):
    """The pixels around every spot: (batch, spots, kernel * kernel, channels)."""
    _, height, width, channels = x.shape
    edge, wide = kernel // 2, width + kernel - 1
    x = ops.pad(x, ((0, 0), (edge, edge), (edge, edge), (0, 0)))
    corner = (np.arange(0, height, stride)[:, None] * wide + np.arange(0, width, stride)).reshape(-1, 1)
    square = (np.arange(kernel)[:, None] * wide + np.arange(kernel)).reshape(-1)
    return ops.take(ops.reshape(x, (-1, (height + kernel - 1) * wide, channels)), (corner + square).astype("int32"), axis=1)
`;

export const DYNAMIC_KERAS: Record<string, string> = {
  involution: `${AROUND("pixels_around")}

def involution(kernel, group, stride=1):
    """Every pixel makes its own filter and uses it on the pixels around it."""

    def apply(x):
        channels = x.shape[-1]
        groups = channels // group
        y = layers.AveragePooling2D(stride, padding="same")(x) if stride > 1 else x
        filters = layers.Conv2D(kernel**2 * groups, 1)(conv_norm(max(1, channels // 4), act="relu")(y))
        _, height, width, _ = filters.shape
        filters = ops.reshape(filters, (-1, height * width, kernel**2, groups, 1))
        near = ops.reshape(pixels_around(x, kernel, stride), (-1, height * width, kernel**2, groups, group))
        return ops.reshape(ops.sum(filters * near, axis=2), (-1, height, width, channels))

    return apply`,
  rednet: `
def rednet_block(outputs, stride, kernel, group):
    """The bottleneck of ResNet with an involution in the middle, as in RedNet."""

    def apply(x):
        y = conv_norm(max(1, outputs // 4), act="relu")(x)
        y = layers.BatchNormalization()(involution(kernel, group, stride)(y))
        y = conv_norm(outputs)(layers.Activation("relu")(y))
        same = stride == 1 and x.shape[-1] == outputs
        return layers.Activation("relu")(y + (x if same else conv_norm(outputs, 1, stride)(x)))

    return apply`,
  split_attention: `
def split_attention_block(outputs, stride, paths, small):
    """A bottleneck with several 3x3 paths; every channel picks how much of each to use, as in ResNeSt."""
    width = max(1, outputs // 4)

    def apply(x):
        _, height, wide, channels = x.shape
        y = conv_norm(width * paths, 3, act="relu", groups=paths)(conv_norm(width, act="relu")(x))
        seen = ops.reshape(y, (-1, height, wide, paths, width))
        summary = ops.mean(ops.sum(seen, axis=3), axis=(1, 2))
        summary = layers.Activation("relu")(layers.BatchNormalization()(layers.Dense(small)(summary)))
        share = ops.softmax(ops.reshape(layers.Dense(width * paths)(summary), (-1, 1, 1, paths, width)), axis=3)
        y = ops.sum(seen * share, axis=3)
        if stride > 1:
            y = layers.AveragePooling2D(3, strides=stride, padding="same")(y)
        if stride > 1 or channels != outputs:
            x = conv_norm(outputs)(layers.AveragePooling2D(stride, padding="same")(x))
        return layers.Activation("relu")(conv_norm(outputs)(y) + x)

    return apply`,
  omni: `${AROUND("spots_around")}

@keras.saving.register_keras_serializable()
class OmniFilter(layers.Layer):
    """Filter every picture with its own blend of filter sets, turned up or down by place."""

    def __init__(self, outputs, stride, banks, **kwargs):
        super().__init__(**kwargs)
        self.outputs, self.stride, self.banks = outputs, stride, banks

    def build(self, shape):
        inputs = shape[0][-1]
        random = keras.initializers.RandomNormal(stddev=(2 / (9 * inputs)) ** 0.5)
        self.weight = self.add_weight(shape=(self.banks, 9, inputs, self.outputs), initializer=random)

    def call(self, inputs):
        x, place, *share = inputs
        _, height, width, channels = x.shape
        weight = ops.einsum("bn,npio->bpio", share[0], self.weight) if share else self.weight
        weight = ops.reshape(weight * place[:, :, None, None], (-1, 9 * channels, self.outputs))
        near = spots_around(x, 3, self.stride)
        y = ops.matmul(ops.reshape(near, (-1, near.shape[1], 9 * channels)), weight)
        return ops.reshape(y, (-1, -(-height // self.stride), -(-width // self.stride), self.outputs))


def omni_conv(outputs, stride, banks):
    """A 3x3 convolution adjusted for every picture in four ways (ODConv)."""

    def apply(x):
        channels = x.shape[-1]
        seen = conv_norm(max(16, channels // 16), act="relu")(layers.GlobalAveragePooling2D(keepdims=True)(x))
        place = layers.Reshape((9,))(layers.Dense(9, activation="sigmoid")(seen))
        share = [layers.Reshape((banks,))(layers.Dense(banks, activation="softmax")(seen))] if banks > 1 else []
        x = x * layers.Dense(channels, activation="sigmoid")(seen)
        return OmniFilter(outputs, stride, banks)([x, place, *share]) * layers.Dense(outputs, activation="sigmoid")(seen)

    return apply


def omni_block(outputs, stride, banks):
    """The basic block of ResNet with two ODConv layers."""

    def apply(x):
        y = layers.BatchNormalization()(omni_conv(outputs, stride, banks)(x))
        y = layers.BatchNormalization()(omni_conv(outputs, 1, banks)(layers.Activation("relu")(y)))
        same = stride == 1 and x.shape[-1] == outputs
        return layers.Activation("relu")(y + (x if same else conv_norm(outputs, 1, stride)(x)))

    return apply`,
  deformable: `
@keras.saving.register_keras_serializable()
class ReadPlaces(layers.Layer):
    """Read 9 moved places around every pixel and add them up by their share."""

    def __init__(self, groups, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups

    def call(self, inputs):
        maps, move, share = inputs
        _, height, width, channels = maps.shape
        groups, spots, size = self.groups, height * width, channels // self.groups
        rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        square = np.array([(row, col) for row in (-1, 0, 1) for col in (-1, 0, 1)])
        start = (np.stack([rows, cols], axis=-1).reshape(-1, 1, 1, 2) + square).astype("float32")
        places = ops.transpose(ops.reshape(move, (-1, spots, groups, 9, 2)) + start, (0, 2, 1, 3, 4))
        places = ops.reshape(places, (-1, groups, spots * 9, 2))
        maps = ops.transpose(ops.reshape(maps, (-1, spots, groups, size)), (0, 2, 1, 3))
        corner = ops.floor(places)
        part = places - corner
        found = 0.0
        for down, right in ((0, 0), (0, 1), (1, 0), (1, 1)):  # blend the four pixels around each place
            row, col = corner[..., 0] + down, corner[..., 1] + right
            near_row, near_col = ops.clip(row, 0, height - 1), ops.clip(col, 0, width - 1)
            inside = ops.cast(ops.logical_and(ops.equal(row, near_row), ops.equal(col, near_col)), maps.dtype)
            weight = inside * ops.abs(1 - down - part[..., 0]) * ops.abs(1 - right - part[..., 1])
            index = ops.repeat(ops.cast(near_row * width + near_col, "int32")[..., None], size, axis=-1)
            found = found + ops.take_along_axis(maps, index, axis=2) * weight[..., None]
        found = ops.reshape(found, (-1, groups, spots, 9, size))
        share = ops.transpose(ops.softmax(ops.reshape(share, (-1, spots, groups, 9)), axis=-1), (0, 2, 1, 3))
        y = ops.transpose(ops.sum(found * share[..., None], axis=3), (0, 2, 1, 3))
        return ops.reshape(y, (-1, height, width, channels))


@keras.saving.register_keras_serializable()
class ChannelGain(layers.Layer):
    """One learned volume per channel."""

    def build(self, shape):
        self.gain = self.add_weight(shape=(shape[-1],), initializer="ones")

    def call(self, x):
        return x * self.gain


def deformable_block(groups, ratio):
    """A deformable convolution and a small dense network, as in InternImage."""

    def apply(x):
        width = x.shape[-1]
        y = layers.LayerNormalization(epsilon=1e-6)(x)
        seen = layers.LayerNormalization(epsilon=1e-6)(layers.DepthwiseConv2D(3, padding="same")(y))
        seen = layers.Activation("gelu")(seen)
        # both start at zero: a plain 3x3 square
        move, share = (layers.Dense(groups * size, kernel_initializer="zeros")(seen) for size in (18, 9))
        y = layers.Dense(width)(ReadPlaces(groups)([layers.Dense(width)(y), move, share]))
        x = x + ChannelGain()(y)
        y = layers.Dense(ratio * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(x))
        return x + ChannelGain()(layers.Dense(width)(y))

    return apply`,
};
