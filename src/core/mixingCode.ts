/** Python for the layers in mixing.ts. Kept apart so the landing page does not have to download it. */

export const MIXING_TORCH: Record<string, string> = {
  highway: `
class Highway(nn.Module):
    """A dense layer with a gate between changing the input and letting it through."""

    def __init__(self, width):
        super().__init__()
        self.change, self.gate = nn.Linear(width, width), nn.Linear(width, width)
        nn.init.constant_(self.gate.bias, -2.0)  # start by letting nearly everything through

    def forward(self, x):
        share = self.gate(x).sigmoid()
        return share * torch.relu(self.change(x)) + (1 - share) * x`,
  kan: `
class KAN(nn.Module):
    """A learned curve on every connection, built from smooth cubic pieces (B-splines)."""

    def __init__(self, inputs, outputs, grid):
        super().__init__()
        self.register_buffer("marks", torch.arange(-3, grid + 4) * 2 / grid - 1)  # from -1 to 1, and three beyond each end
        self.base = nn.Parameter(torch.randn(inputs, outputs) * inputs**-0.5)
        self.scale = nn.Parameter(torch.ones(inputs, outputs))
        self.curve = nn.Parameter(torch.randn(inputs, grid + 3, outputs) * 0.1 * inputs**-0.5)

    def pieces(self, x):
        """How much each piece of the curve counts at x."""
        x, marks = x.unsqueeze(-1), self.marks
        near = ((x >= marks[:-1]) & (x < marks[1:])).to(x.dtype)
        for p in (1, 2, 3):
            rise = (x - marks[: -p - 1]) / (marks[p:-1] - marks[: -p - 1])
            fall = (marks[p + 1 :] - x) / (marks[p + 1 :] - marks[1:-p])
            near = rise * near[..., :-1] + fall * near[..., 1:]
        return near

    def forward(self, x):
        near = self.pieces(torch.tanh(x)).flatten(-2)  # tanh keeps every input on the curve
        return nn.functional.silu(x) @ self.base + near @ (self.curve * self.scale.unsqueeze(1)).flatten(0, 1)`,
  fourier: `
class FourierMix(nn.Module):
    """Mix steps and features with a Fourier transform, as in FNet."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + torch.fft.fft2(x).real)`,
  gated_mlp: `
class GatedMLP(nn.Module):
    """Dense layers where one half, mixed across the steps, gates the other half, as in gMLP."""

    def __init__(self, steps, width, inner, causal):
        super().__init__()
        self.causal = causal
        self.norm, self.level = nn.LayerNorm(width), nn.LayerNorm(inner // 2)
        self.up, self.down = nn.Linear(width, inner), nn.Linear(inner // 2, width)
        self.across = nn.Parameter(torch.randn(steps, steps) * 0.001)  # starts as a plain dense block
        self.lean = nn.Parameter(torch.ones(steps, 1))

    def forward(self, x):
        value, gate = nn.functional.gelu(self.up(self.norm(x))).chunk(2, dim=-1)
        across = self.across.tril() if self.causal else self.across
        return x + self.down(value * (across @ self.level(gate) + self.lean))`,
  wavenet: `
class WaveNetBlock(nn.Module):
    """A gated filter that only looks back and skips over steps, as in WaveNet."""

    def __init__(self, width, gap, kernel):
        super().__init__()
        self.back = (kernel - 1) * gap
        self.filter = nn.Conv1d(width, 2 * width, kernel, dilation=gap)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        past = nn.functional.pad(x.transpose(1, 2), (self.back, 0))  # nothing after the current step
        value, gate = self.filter(past).transpose(1, 2).chunk(2, dim=-1)
        return x + self.out(torch.tanh(value) * torch.sigmoid(gate))`,
  temporal: `
class TemporalBlock(nn.Module):
    """Two spaced filters that only look back, with a shortcut: the block of a TCN."""

    def __init__(self, inputs, outputs, gap, kernel):
        super().__init__()
        self.back = (kernel - 1) * gap
        norm = nn.utils.parametrizations.weight_norm  # learns the size and the direction of each filter apart
        self.one = norm(nn.Conv1d(inputs, outputs, kernel, dilation=gap))
        self.two = norm(nn.Conv1d(outputs, outputs, kernel, dilation=gap))
        self.shortcut = nn.Identity() if inputs == outputs else nn.Conv1d(inputs, outputs, 1)

    def forward(self, x):
        x = y = x.transpose(1, 2)
        for step in (self.one, self.two):
            y = torch.relu(step(nn.functional.pad(y, (self.back, 0))))  # nothing after the current step
        return torch.relu(y + self.shortcut(x)).transpose(1, 2)`,
  long_filter: `
def long_filter(x, kernel):
    """Slide a filter as long as the text over every channel. Fourier transforms keep it fast."""
    steps = x.shape[1]
    size = 2 * steps  # twice the room, so the end cannot wrap around to the start
    product = torch.fft.rfft(x, size, dim=1) * torch.fft.rfft(kernel, size, dim=0)
    return torch.fft.irfft(product, size, dim=1)[:, :steps]`,
  state_space: `
class StateSpace(nn.Module):
    """Remember the past as a mix of fading waves: S4 in its diagonal form (S4D)."""

    def __init__(self, width, waves):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.pace = nn.Parameter(torch.rand(width) * 4.6 - 6.9)  # log of a step size between 0.001 and 0.1
        self.fade = nn.Parameter(torch.full((width, waves), 0.5).log())
        self.turn = nn.Parameter(torch.pi * torch.arange(waves).float().repeat(width, 1))
        self.read = nn.Parameter(torch.randn(width, waves, 2) * 0.5**0.5)
        self.direct = nn.Parameter(torch.randn(width))
        self.out = nn.Linear(width, 2 * width)

    def forward(self, x):
        wave = torch.complex(-self.fade.exp(), self.turn)
        step = wave * self.pace.exp()[:, None]
        read = torch.view_as_complex(self.read) * (step.exp() - 1) / wave
        later = torch.arange(x.shape[1], device=x.device)[:, None, None]
        kernel = 2 * (read * (step * later).exp()).sum(dim=-1).real  # what is left of one step after each delay
        y = self.norm(x)
        y = nn.functional.gelu(long_filter(y, kernel) + self.direct * y)
        return x + nn.functional.glu(self.out(y), dim=-1)`,
  hyena: `
class Hyena(nn.Module):
    """A filter as long as the text, written by a small network, between two gates."""

    def __init__(self, width, steps):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.split, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.recent = nn.Conv1d(3 * width, 3 * width, 3, padding=2, groups=3 * width)
        self.write = nn.ModuleList([nn.Linear(3, 64), nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, width, bias=False)])
        self.direct = nn.Parameter(torch.randn(width))
        place = torch.linspace(0, 1, steps)[:, None]
        self.register_buffer("place", torch.cat([place, torch.cos(2 * torch.pi * place), torch.sin(2 * torch.pi * place)], dim=1))
        self.register_buffer("fade", torch.exp(-place * torch.linspace(3.07, 15.35, width)))  # each channel reaches back differently far

    def forward(self, x):
        steps = x.shape[1]
        y = self.recent(self.split(self.norm(x)).transpose(1, 2))[..., :steps].transpose(1, 2)
        first, second, value = y.chunk(3, dim=-1)
        kernel = self.place[:steps]
        for layer in self.write[:-1]:
            kernel = torch.sin(layer(kernel))
        kernel = self.write[-1](kernel) * self.fade[:steps]
        value = second * value
        return x + self.out(first * (long_filter(value, kernel) + self.direct * value))`,
  short_conv: `
class ShortConv(nn.Module):
    """A glance at the last few steps between two gates, as in LFM2."""

    def __init__(self, width, kernel):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.split, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.recent = nn.Conv1d(width, width, kernel, padding=kernel - 1, groups=width, bias=False)

    def forward(self, x):
        before, after, y = self.split(self.norm(x)).chunk(3, dim=-1)
        y = self.recent((before * y).transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        return x + self.out(after * y)`,
  captions: `
def spell(text, steps):
    """Letters as numbers from 1 to 95, with empty steps (0) in front so every caption ends at the last step."""
    ids = [min(max(ord(letter) - 31, 1), 95) for letter in text.lower()][-steps:]
    return [0] * (steps - len(ids)) + ids


class Captions(nn.Module):
    """One caption per class. They are not saved with the weights, so you can name other classes later."""

    def __init__(self, names, pattern, steps):
        super().__init__()
        self.register_buffer("letters", torch.tensor([spell(pattern.format(name), steps) for name in names]), persistent=False)

    def forward(self, x):
        return self.letters  # the same for every x`,
  match: `
class Match(nn.Module):
    """Score everything against every caption by the angle between the two, as in CLIP."""

    def __init__(self):
        super().__init__()
        self.sharpness = nn.Parameter(torch.tensor(2.6593))  # learned: how much a small difference counts

    def forward(self, seen, captions):
        seen, captions = nn.functional.normalize(seen, dim=-1), nn.functional.normalize(captions, dim=-1)
        return self.sharpness.exp().clamp(max=100) * seen @ captions.T`,
};

export const MIXING_KERAS: Record<string, string> = {
  highway: `
def highway(width):
    """A dense layer with a gate between changing the input and letting it through."""

    def apply(x):  # the gate starts by letting nearly everything through
        share = layers.Dense(width, activation="sigmoid", bias_initializer=keras.initializers.Constant(-2.0))(x)
        return share * layers.Dense(width, activation="relu")(x) + (1 - share) * x

    return apply`,
  kan: `
@keras.saving.register_keras_serializable()
class Curves(layers.Layer):
    """A learned curve on every connection, built from smooth cubic pieces (B-splines)."""

    def __init__(self, units, grid, **kwargs):
        super().__init__(**kwargs)
        self.units, self.grid = units, grid

    def build(self, shape):
        inputs = shape[-1]
        small = keras.initializers.RandomNormal(stddev=0.1 * inputs**-0.5)
        self.base = self.add_weight(shape=(inputs, self.units), initializer=keras.initializers.RandomNormal(stddev=inputs**-0.5))
        self.scale = self.add_weight(shape=(inputs, self.units), initializer="ones")
        self.curve = self.add_weight(shape=(inputs, self.grid + 3, self.units), initializer=small)

    def pieces(self, x):
        """How much each piece of the curve counts at x."""
        marks = (np.arange(-3, self.grid + 4) * 2 / self.grid - 1).astype("float32")  # from -1 to 1, and three beyond each end
        x = ops.expand_dims(x, -1)
        near = ops.cast((x >= marks[:-1]) & (x < marks[1:]), x.dtype)
        for p in (1, 2, 3):
            rise = (x - marks[: -p - 1]) / (marks[p:-1] - marks[: -p - 1])
            fall = (marks[p + 1 :] - x) / (marks[p + 1 :] - marks[1:-p])
            near = rise * near[..., :-1] + fall * near[..., 1:]
        return near

    def call(self, x):
        count = x.shape[-1] * (self.grid + 3)
        near = ops.reshape(self.pieces(ops.tanh(x)), (-1, *x.shape[1:-1], count))  # tanh keeps every input on the curve
        curve = ops.reshape(self.curve * ops.expand_dims(self.scale, 1), (count, self.units))
        return ops.matmul(ops.silu(x), self.base) + ops.matmul(near, curve)


def kan(inputs, outputs, grid):
    return Curves(outputs, grid)`,
  fourier: `
def fourier_mix(width):
    """Mix steps and features with a Fourier transform, as in FNet."""

    def apply(x):
        real, _ = ops.fft2((x, ops.zeros_like(x)))
        return layers.LayerNormalization(epsilon=1e-5)(x + real)

    return apply`,
  gated_mlp: `
@keras.saving.register_keras_serializable()
class AcrossSteps(layers.Layer):
    """One learned table of how much every step listens to every other."""

    def __init__(self, causal, **kwargs):
        super().__init__(**kwargs)
        self.causal = causal

    def build(self, shape):  # starts as a plain dense block
        self.across = self.add_weight(shape=(shape[1], shape[1]), initializer=keras.initializers.RandomNormal(stddev=0.001))
        self.lean = self.add_weight(shape=(shape[1], 1), initializer="ones")

    def call(self, x):
        return ops.matmul(ops.tril(self.across) if self.causal else self.across, x) + self.lean


def gated_mlp(steps, width, inner, causal):
    """Dense layers where one half, mixed across the steps, gates the other half, as in gMLP."""

    def apply(x):
        y = ops.gelu(layers.Dense(inner)(layers.LayerNormalization(epsilon=1e-5)(x)), approximate=False)
        value, gate = ops.split(y, 2, axis=-1)
        gate = AcrossSteps(causal)(layers.LayerNormalization(epsilon=1e-5)(gate))
        return x + layers.Dense(width)(value * gate)

    return apply`,
  wavenet: `
def wavenet_block(width, gap, kernel):
    """A gated filter that only looks back and skips over steps, as in WaveNet."""

    def apply(x):
        value, gate = ops.split(layers.Conv1D(2 * width, kernel, dilation_rate=gap, padding="causal")(x), 2, axis=-1)
        return x + layers.Dense(width)(ops.tanh(value) * ops.sigmoid(gate))

    return apply`,
  temporal: `
@keras.saving.register_keras_serializable()
class LookBack(layers.Layer):
    """A spaced filter that never sees later steps, and learns its size and direction apart (weight norm)."""

    def __init__(self, filters, kernel, gap, **kwargs):
        super().__init__(**kwargs)
        self.filters, self.size, self.gap = filters, kernel, gap

    def build(self, shape):
        self.direction = self.add_weight(shape=(self.size, shape[-1], self.filters), initializer="random_normal")
        self.length = self.add_weight(shape=(self.filters,), initializer="ones")
        self.lean = self.add_weight(shape=(self.filters,), initializer="zeros")

    def call(self, x):
        kernel = self.direction * self.length / ops.sqrt(ops.sum(ops.square(self.direction), axis=(0, 1)))
        x = ops.pad(x, ((0, 0), ((self.size - 1) * self.gap, 0), (0, 0)))
        return ops.relu(ops.conv(x, kernel, 1, "valid", data_format="channels_last", dilation_rate=self.gap) + self.lean)


def temporal_block(inputs, outputs, gap, kernel):
    """Two spaced filters that only look back, with a shortcut: the block of a TCN."""

    def apply(x):
        y = LookBack(outputs, kernel, gap)(LookBack(outputs, kernel, gap)(x))
        return ops.relu(y + (x if inputs == outputs else layers.Dense(outputs)(x)))

    return apply`,
  long_filter: `
def long_filter(x, kernel):
    """Slide a filter as long as the text over every channel. Fourier transforms keep it fast."""
    steps = x.shape[1]
    size = 2 * steps  # twice the room, so the end cannot wrap around to the start
    a, b = ops.rfft(ops.transpose(x, (0, 2, 1)), size)
    c, d = ops.rfft(ops.transpose(kernel), size)
    y = ops.irfft((a * c - b * d, a * d + b * c), size)
    return ops.transpose(y[..., :steps], (0, 2, 1))`,
  state_space: `
@keras.saving.register_keras_serializable()
class Waves(layers.Layer):
    """Remember the past as a mix of fading waves: S4 in its diagonal form (S4D)."""

    def __init__(self, waves, **kwargs):
        super().__init__(**kwargs)
        self.waves = waves

    def build(self, shape):
        width = shape[-1]
        random = keras.initializers.RandomNormal
        self.pace = self.add_weight(shape=(width, 1), initializer=keras.initializers.RandomUniform(-6.9, -2.3))  # log of a step size
        self.fade = self.add_weight(shape=(width, self.waves), initializer=keras.initializers.Constant(np.log(0.5)))
        self.turn = self.add_weight(shape=(width, self.waves), initializer="zeros")
        self.turn.assign(np.tile(np.pi * np.arange(self.waves), (width, 1)))
        self.read = self.add_weight(shape=(2, width, self.waves), initializer=random(stddev=0.5**0.5))
        self.direct = self.add_weight(shape=(width,), initializer=random(stddev=1.0))

    def call(self, x):
        step, fade, turn = ops.exp(self.pace), -ops.exp(self.fade), ops.convert_to_tensor(self.turn)
        # (exp(wave * step) - 1) / wave, with the real and imaginary parts written out
        a, b = ops.exp(fade * step) * ops.cos(turn * step) - 1, ops.exp(fade * step) * ops.sin(turn * step)
        size = fade**2 + turn**2
        a, b = (a * fade + b * turn) / size, (b * fade - a * turn) / size
        real, other = self.read[0] * a - self.read[1] * b, self.read[0] * b + self.read[1] * a
        later = ops.reshape(ops.arange(x.shape[1], dtype="float32"), (-1, 1, 1)) * step
        kernel = ops.exp(fade * later) * (real * ops.cos(turn * later) - other * ops.sin(turn * later))
        return long_filter(x, 2 * ops.sum(kernel, axis=-1)) + self.direct * x


def state_space(width, waves):
    """The S4 block: waves, then a gated dense layer."""

    def apply(x):
        y = ops.gelu(Waves(waves)(layers.LayerNormalization(epsilon=1e-5)(x)), approximate=False)
        value, gate = ops.split(layers.Dense(2 * width)(y), 2, axis=-1)
        return x + value * ops.sigmoid(gate)

    return apply`,
  hyena: `
@keras.saving.register_keras_serializable()
class WrittenFilter(layers.Layer):
    """A filter as long as the text. A small network writes it from the position alone."""

    def build(self, shape):
        _, steps, width = shape
        place = np.linspace(0, 1, steps)[:, None]
        self.place = np.concatenate([place, np.cos(2 * np.pi * place), np.sin(2 * np.pi * place)], axis=1).astype("float32")
        self.fade = np.exp(-place * np.linspace(3.07, 15.35, width)).astype("float32")  # each channel reaches back differently far
        self.write = [layers.Dense(64, activation=ops.sin) for _ in range(3)] + [layers.Dense(width, use_bias=False)]
        for layer, size in zip(self.write, (3, 64, 64, 64)):
            layer.build((None, size))
        self.direct = self.add_weight(shape=(width,), initializer=keras.initializers.RandomNormal(stddev=1.0))

    def call(self, x):
        kernel = ops.convert_to_tensor(self.place)
        for layer in self.write:
            kernel = layer(kernel)
        return long_filter(x, kernel * ops.convert_to_tensor(self.fade)) + self.direct * x


def hyena(width, steps):
    """A filter as long as the text between two gates."""

    def apply(x):
        y = layers.Dense(3 * width)(layers.LayerNormalization(epsilon=1e-5)(x))
        y = layers.DepthwiseConv1D(3)(layers.ZeroPadding1D((2, 0))(y))
        first, second, value = ops.split(y, 3, axis=-1)
        return x + layers.Dense(width)(first * WrittenFilter()(second * value))

    return apply`,
  short_conv: `
def short_conv(width, kernel):
    """A glance at the last few steps between two gates, as in LFM2."""

    def apply(x):
        y = layers.Dense(3 * width, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x))
        before, after, y = ops.split(y, 3, axis=-1)
        y = layers.DepthwiseConv1D(kernel, use_bias=False)(layers.ZeroPadding1D((kernel - 1, 0))(before * y))
        return x + layers.Dense(width, use_bias=False)(after * y)

    return apply`,
  captions: `
def spell(text, steps):
    """Letters as numbers from 1 to 95, with empty steps (0) in front so every caption ends at the last step."""
    ids = [min(max(ord(letter) - 31, 1), 95) for letter in text.lower()][-steps:]
    return [0] * (steps - len(ids)) + ids


@keras.saving.register_keras_serializable()
class Captions(layers.Layer):
    """One caption per class, the same for every input."""

    def __init__(self, names, pattern, steps, **kwargs):
        super().__init__(**kwargs)
        self.names, self.pattern, self.steps = list(names), pattern, steps
        self.letters = np.array([spell(pattern.format(name), steps) for name in names], dtype="int32")

    def call(self, x):
        return ops.convert_to_tensor(self.letters)

    def get_config(self):
        return {**super().get_config(), "names": self.names, "pattern": self.pattern, "steps": self.steps}`,
  match: `
@keras.saving.register_keras_serializable()
class Match(layers.Layer):
    """Score everything against every caption by the angle between the two, as in CLIP."""

    def build(self, *shapes):
        self.sharpness = self.add_weight(shape=(), initializer=keras.initializers.Constant(2.6593))  # how much a small difference counts

    def call(self, seen, captions):
        seen, captions = ops.normalize(seen, axis=-1), ops.normalize(captions, axis=-1)
        return ops.minimum(ops.exp(self.sharpness), 100.0) * ops.matmul(seen, ops.transpose(captions))`,
};
