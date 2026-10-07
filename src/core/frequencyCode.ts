/** Python for the blocks in frequency.ts. */
export const FREQUENCY_TORCH: Record<string, string> = {
  resmlp: `
class ResMLPAffine(nn.Module):
    """A learned scale and shift per feature. ResMLP uses it in place of a norm."""

    def __init__(self, width):
        super().__init__()
        self.scale, self.shift = nn.Parameter(torch.ones(width)), nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x * self.scale + self.shift


class ResMLPBlock(nn.Module):
    """One dense layer mixes the steps, a small dense network mixes the features, as in ResMLP."""

    def __init__(self, steps, width, ratio):
        super().__init__()
        self.norm1, self.norm2 = ResMLPAffine(width), ResMLPAffine(width)
        self.steps = nn.Linear(steps, steps)
        self.dense = nn.Sequential(nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width))
        self.volume1, self.volume2 = nn.Parameter(torch.full((width,), 0.1)), nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        x = x + self.volume1 * self.steps(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.volume2 * self.dense(self.norm2(x))`,
  global_filter: `
class GlobalFilter(nn.Module):
    """Change the strength and position of every wave in the picture."""

    def __init__(self, width, high, wide):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(high, wide // 2 + 1, width, 2) * 0.02)  # real and imaginary parts

    def forward(self, x):
        waves = torch.fft.rfft2(x, dim=(1, 2)) * torch.view_as_complex(self.weight)
        return torch.fft.irfft2(waves, s=x.shape[1:3], dim=(1, 2))


class GlobalFilterBlock(nn.Module):
    """A filter as large as the picture, then a small dense network, as in GFNet."""

    def __init__(self, width, high, wide, ratio):
        super().__init__()
        self.steps = nn.Sequential(
            nn.LayerNorm(width, eps=1e-6), GlobalFilter(width, high, wide), nn.LayerNorm(width, eps=1e-6),
            nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width),
        )

    def forward(self, x):
        return x + self.steps(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)`,
  spatial_shift: `
def spatial_shift(x):
    """Move each quarter of the channels one place: right, left, down, up. The edge keeps what it had."""
    part = x.shape[-1] // 4
    a, b, c, d = x.tensor_split([part, 2 * part, 3 * part], dim=-1)
    a = torch.cat([a[:, :, :1], a[:, :, :-1]], dim=2)
    b = torch.cat([b[:, :, 1:], b[:, :, -1:]], dim=2)
    c = torch.cat([c[:, :1], c[:, :-1]], dim=1)
    d = torch.cat([d[:, 1:], d[:, -1:]], dim=1)
    return torch.cat([a, b, c, d], dim=-1)


class SpatialShiftBlock(nn.Module):
    """Dense layers that see their neighbors because the channels were moved, as in S2-MLP."""

    def __init__(self, width, ratio):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.before, self.after = nn.Linear(width, width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = x + self.after(spatial_shift(nn.functional.gelu(self.before(self.norm(x)))))
        return (x + self.dense(x)).permute(0, 3, 1, 2)`,
  recursive_gate: `
class RecursiveGateBlock(nn.Module):
    """Multiply by filtered copies, round after round, then a small dense network, as in HorNet."""

    def __init__(self, width, order, kernel):
        super().__init__()
        self.sizes = [width // 2**i for i in reversed(range(order))]  # each round has twice the channels
        total = sum(self.sizes)
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.start = nn.Linear(width, self.sizes[0] + total)
        self.filter = nn.Conv2d(total, total, kernel, padding=kernel // 2, groups=total)
        self.grow = nn.ModuleList(nn.Linear(a, b) for a, b in zip(self.sizes, self.sizes[1:]))
        self.end = nn.Linear(width, width)
        self.dense = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.volume1, self.volume2 = nn.Parameter(torch.full((width,), 1e-6)), nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        y, rest = self.start(self.norm1(x)).split([self.sizes[0], sum(self.sizes)], dim=-1)
        seen = self.filter(rest.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) / 3  # smaller numbers keep the products calm
        first, *others = seen.split(self.sizes, dim=-1)
        y = y * first
        for grow, other in zip(self.grow, others):
            y = grow(y) * other
        x = x + self.volume1 * self.end(y)
        return (x + self.volume2 * self.dense(self.norm2(x))).permute(0, 3, 1, 2)`,
};

export const FREQUENCY_KERAS: Record<string, string> = {
  resmlp: `
@keras.saving.register_keras_serializable()
class ResMLPAffine(layers.Layer):
    """A learned scale per feature, and a shift if wanted. ResMLP uses it in place of a norm."""

    def __init__(self, start=1.0, shifts=True, **kwargs):
        super().__init__(**kwargs)
        self.start, self.shifts = start, shifts

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(self.start))
        self.shift = self.add_weight(shape=(shape[-1],), initializer="zeros") if self.shifts else None

    def call(self, x):
        return x * self.scale + self.shift if self.shifts else x * self.scale

    def get_config(self):
        return {**super().get_config(), "start": self.start, "shifts": self.shifts}


def resmlp_block(ratio):
    """One dense layer mixes the steps, a small dense network mixes the features, as in ResMLP."""

    def apply(x):
        steps, width = x.shape[1:]
        y = layers.Dense(steps)(layers.Permute((2, 1))(ResMLPAffine()(x)))
        x = layers.Add()([x, ResMLPAffine(0.1, shifts=False)(layers.Permute((2, 1))(y))])
        y = layers.Dense(width)(layers.Dense(ratio * width, activation="gelu")(ResMLPAffine()(x)))
        return layers.Add()([x, ResMLPAffine(0.1, shifts=False)(y)])

    return apply`,
  global_filter: `
@keras.saving.register_keras_serializable()
class GlobalFilter(layers.Layer):
    """Change the strength and position of every wave in the picture."""

    def build(self, shape):
        size = (shape[3], shape[2] // 2 + 1, shape[1])
        self.real = self.add_weight(shape=size, initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.imaginary = self.add_weight(shape=size, initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        high, wide, width = x.shape[1:]
        turn = lambda y: ops.transpose(y, (0, 1, 3, 2))
        a, b = ops.rfft(ops.transpose(x, (0, 3, 1, 2)), wide)  # along the rows
        a, b = ops.fft((turn(a), turn(b)))  # then along the columns
        a, b = a * self.real - b * self.imaginary, a * self.imaginary + b * self.real
        a, b = ops.fft((a, -b))  # flipping the sign before and after runs it backwards
        y = ops.irfft((turn(a) / high, -turn(b) / high), wide)
        return ops.reshape(ops.transpose(y, (0, 2, 3, 1)), (-1, high, wide, width))


def global_filter_block(ratio):
    """A filter as large as the picture, then a small dense network, as in GFNet."""

    def apply(x):
        width = x.shape[-1]
        y = GlobalFilter()(layers.LayerNormalization(epsilon=1e-6)(x))
        y = layers.Dense(ratio * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(y))
        return layers.Add()([x, layers.Dense(width)(y)])

    return apply`,
  spatial_shift: `
def spatial_shift(x):
    """Move each quarter of the channels one place: right, left, down, up. The edge keeps what it had."""
    part = x.shape[-1] // 4
    a, b, c, d = ops.split(x, [part, 2 * part, 3 * part], axis=-1)
    a = ops.concatenate([a[:, :, :1], a[:, :, :-1]], axis=2)
    b = ops.concatenate([b[:, :, 1:], b[:, :, -1:]], axis=2)
    c = ops.concatenate([c[:, :1], c[:, :-1]], axis=1)
    d = ops.concatenate([d[:, 1:], d[:, -1:]], axis=1)
    return ops.concatenate([a, b, c, d], axis=-1)


def spatial_shift_block(ratio):
    """Dense layers that see their neighbors because the channels were moved, as in S2-MLP."""

    def apply(x):
        width = x.shape[-1]
        y = layers.Dense(width, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
        x = layers.Add()([x, layers.Dense(width)(spatial_shift(y))])
        y = layers.Dense(ratio * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Add()([x, layers.Dense(width)(y)])

    return apply`,
  recursive_gate: `
@keras.saving.register_keras_serializable()
class HorNetVolume(layers.Layer):
    """One learned volume per channel, starting almost silent."""

    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(1e-6))

    def call(self, x):
        return x * self.scale


def recursive_gate_block(order, kernel):
    """Multiply by filtered copies, round after round, then a small dense network, as in HorNet."""

    def apply(x):
        width = x.shape[-1]
        sizes = [width // 2**i for i in reversed(range(order))]  # each round has twice the channels
        y = layers.Dense(sizes[0] + sum(sizes))(layers.LayerNormalization(epsilon=1e-6)(x))
        y, rest = y[..., : sizes[0]], y[..., sizes[0] :]
        seen = layers.DepthwiseConv2D(kernel, padding="same")(rest) / 3  # smaller numbers keep the products calm
        y, start = y * seen[..., : sizes[0]], sizes[0]
        for size in sizes[1:]:
            y, start = layers.Dense(size)(y) * seen[..., start : start + size], start + size
        x = layers.Add()([x, HorNetVolume()(layers.Dense(width)(y))])
        y = layers.Dense(4 * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(x))
        return layers.Add()([x, HorNetVolume()(layers.Dense(width)(y))])

    return apply`,
};
