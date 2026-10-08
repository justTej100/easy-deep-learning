/** Python for the blocks in statespace.ts. */
export const STATESPACE_TORCH: Record<string, string> = {
  s5_block: `
class S5Block(nn.Module):
    """One state of fading, turning numbers shared by all channels, then a gate: the S5 layer."""

    def __init__(self, width, state):
        super().__init__()
        self.norm, self.gate = nn.LayerNorm(width), nn.Linear(width, width)
        root = (2 * torch.arange(2.0 * state) + 1).sqrt()
        lower = torch.outer(root, root).tril(-1) / 2
        self.turn = nn.Parameter(torch.linalg.eigvalsh(1j * (lower - lower.T))[state:].float())  # speeds that suit a long memory (HiPPO)
        self.fade = nn.Parameter(torch.full((state,), -0.5))
        self.pace = nn.Parameter(torch.rand(state) * 4.6 - 6.9)  # log of a step size between 0.001 and 0.1
        self.write = nn.Parameter(torch.randn(2, width, state) * (2 * width) ** -0.5)
        self.read = nn.Parameter(torch.randn(2, state, width) * 0.5**0.5)
        self.direct = nn.Parameter(torch.randn(width))

    def forward(self, x):
        y = self.norm(x)
        wave = torch.complex(self.fade.clamp(max=-1e-4), self.turn)
        step = wave * self.pace.exp()
        write = torch.complex(self.write[0], self.write[1]) * (step.exp() - 1) / wave
        left = torch.exp(step * torch.arange(x.shape[1], device=x.device)[:, None])  # what is left of one step after each delay
        a, b = y @ write.real, y @ write.imag
        real = long_filter(a, left.real) - long_filter(b, left.imag)
        other = long_filter(a, left.imag) + long_filter(b, left.real)
        y = nn.functional.gelu(2 * (real @ self.read[0] - other @ self.read[1]) + self.direct * y)
        return x + y * torch.sigmoid(self.gate(y))`,
  mega_block: `
class MegaBlock(nn.Module):
    """Fading averages, then one head of attention between gates: the Mega layer."""

    def __init__(self, width, inner, size, waves, steps):
        super().__init__()
        self.sizes, self.norm = [width, size, inner, width], nn.LayerNorm(width)
        self.pace, self.damp = nn.Parameter(torch.randn(width, waves) * 0.2), nn.Parameter(torch.randn(width, waves) * 0.2)
        self.write = nn.Parameter(torch.randn(width, waves) * 0.02 + 1 - 2 * (torch.arange(waves) % 2))
        self.read, self.direct = nn.Parameter(torch.randn(width, waves)), nn.Parameter(torch.randn(width))
        self.value, self.out = nn.Linear(width, inner), nn.Linear(inner, width)
        self.split = nn.Linear(width, sum(self.sizes))
        self.scale, self.shift = nn.Parameter(torch.randn(2, size) * 0.02), nn.Parameter(torch.zeros(2, size))
        self.near = nn.Parameter(torch.randn(steps) * 0.02)  # a score for every distance

    def forward(self, x):
        y, place = self.norm(x), torch.arange(x.shape[1], device=x.device)
        new = torch.sigmoid(self.pace)
        keep = 1 - new * torch.sigmoid(self.damp)
        kernel = (new * self.write * self.read * keep ** place[:, None, None]).sum(dim=-1) / keep.shape[1] ** 0.5
        smooth = nn.functional.silu(long_filter(y, kernel) + self.direct * y)

        mix, z, gate, now = self.split(smooth).split(self.sizes, dim=-1)
        q, k = nn.functional.silu(z) * self.scale[:, None, None] + self.shift[:, None, None]
        apart = place[:, None] - place
        scores = q @ k.transpose(1, 2) / k.shape[-1] ** 0.5 + self.near[apart.clamp(min=0)]
        scores = scores.masked_fill(apart < 0, float("-inf"))  # hide later steps
        found = scores.softmax(dim=-1) @ nn.functional.silu(self.value(y))
        new = nn.functional.silu(now + self.out(found * nn.functional.silu(gate)))
        return x + torch.sigmoid(mix) * (new - x)`,
  floored_memory: `
class FlooredMemory(nn.Module):
    """A gated memory table that always keeps a learned minimum, as in HGRN2."""

    def __init__(self, width, heads, floor):
        super().__init__()
        self.heads = heads
        self.norm, self.level = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(width, eps=1e-6)
        self.ask, self.keep, self.new, self.out = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.floor = nn.Parameter(torch.full((width,), floor).logit()) if floor else None

    def forward(self, x):
        x = self.norm(x)
        keep = torch.sigmoid(self.keep(x))
        if self.floor is not None:
            floor = torch.sigmoid(self.floor)
            keep = floor + (1 - floor) * keep
        ask, keep, new = (t.unflatten(-1, (self.heads, -1)) for t in (nn.functional.silu(self.ask(x)), keep, self.new(x)))
        memory = run_state(keep.unsqueeze(-2), new.unsqueeze(-1) * (1 - keep).unsqueeze(-2))  # what fades makes room for the new
        return self.out(self.level((memory @ ask.unsqueeze(-1)).flatten(2)))`,
  finch_block: `
class FinchBlock(nn.Module):
    """A table of facts whose fading depends on the text, then a gated dense part: RWKV-6 (Finch)."""

    def __init__(self, width, heads, inner, rank):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2, self.level = nn.LayerNorm(width), nn.LayerNorm(width), nn.GroupNorm(heads, width, eps=64e-5)
        self.blend = nn.Parameter(torch.full((8, width), 0.5))  # how much of the previous step goes into each part
        self.small, self.large = nn.Parameter(torch.zeros(width, 5 * rank)), nn.Parameter(torch.rand(5, rank, width) * 0.02 - 0.01)
        self.small2, self.large2 = nn.Parameter(torch.zeros(width, 2 * rank)), nn.Parameter(torch.rand(2 * rank, width) * 0.02 - 0.01)
        self.fade = nn.Parameter(torch.linspace(-6, -1, width))  # some channels hardly forget at first
        self.now = nn.Parameter(torch.linspace(0.5, 0, width))
        self.ask, self.key, self.value, self.gate, self.out = (nn.Linear(width, width, bias=False) for _ in range(5))
        self.up, self.down, self.gate2 = nn.Linear(width, inner, bias=False), nn.Linear(inner, width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        def split(t):
            return t.unflatten(-1, (self.heads, -1))

        y = self.norm1(x)
        before = previous(y) - y
        hint = torch.tanh((y + before * self.blend[0]) @ self.small).unflatten(-1, (5, -1))
        hint = torch.einsum("btpr,prw->pbtw", hint, self.large)  # the text adjusts the five blends
        fade, k, v, r, gate = y + before * (self.blend[1:6, None, None] + hint)
        keep = torch.exp(-torch.exp(self.fade + torch.tanh(fade @ self.small2) @ self.large2))
        fact = split(self.value(v)).unsqueeze(-1) * split(self.key(k)).unsqueeze(-2)
        memory = run_state(split(keep).unsqueeze(-2), fact)
        older = previous(memory.flatten(2)).view_as(memory)
        found = (older + split(self.now).unsqueeze(-2) * fact) @ split(self.ask(r)).unsqueeze(-1)
        found = self.level(found.reshape(-1, x.shape[-1])).view_as(x)
        x = x + self.out(found * nn.functional.silu(self.gate(gate)))

        y = self.norm2(x)
        k, r = y + (previous(y) - y) * self.blend[6:, None, None]
        return x + torch.sigmoid(self.gate2(r)) * self.down(torch.relu(self.up(k)).square())`,
};

export const STATESPACE_KERAS: Record<string, string> = {
  s5_block: `
@keras.saving.register_keras_serializable()
class SharedWaves(layers.Layer):
    """One state of fading, turning numbers that all channels write to and read from."""

    def __init__(self, state, **kwargs):
        super().__init__(**kwargs)
        self.state = state

    def build(self, shape):
        width, state, random = shape[-1], self.state, keras.initializers.RandomNormal
        root = np.sqrt(2 * np.arange(2 * state) + 1)
        lower = np.tril(np.outer(root, root), -1) / 2
        self.turn = self.add_weight(shape=(state,), initializer="zeros")
        self.turn.assign(np.linalg.eigvalsh(1j * (lower - lower.T))[state:].astype("float32"))  # speeds that suit a long memory (HiPPO)
        self.fade = self.add_weight(shape=(state,), initializer=keras.initializers.Constant(-0.5))
        self.pace = self.add_weight(shape=(state,), initializer=keras.initializers.RandomUniform(-6.9, -2.3))  # log of a step size
        self.write = self.add_weight(shape=(2, width, state), initializer=random(stddev=(2 * width) ** -0.5))
        self.read = self.add_weight(shape=(2, state, width), initializer=random(stddev=0.5**0.5))
        self.direct = self.add_weight(shape=(width,), initializer=random(stddev=1.0))

    def call(self, x):
        step, fade, turn = ops.exp(self.pace), ops.minimum(self.fade, -1e-4), ops.convert_to_tensor(self.turn)
        # (exp(wave * step) - 1) / wave, with the real and imaginary parts written out
        a, b = ops.exp(fade * step) * ops.cos(turn * step) - 1, ops.exp(fade * step) * ops.sin(turn * step)
        size = fade**2 + turn**2
        a, b = (a * fade + b * turn) / size, (b * fade - a * turn) / size
        a, b = self.write[0] * a - self.write[1] * b, self.write[0] * b + self.write[1] * a
        a, b = ops.matmul(x, a), ops.matmul(x, b)
        later = ops.reshape(ops.arange(x.shape[1], dtype="float32"), (-1, 1)) * step
        across, up = ops.exp(fade * later) * ops.cos(turn * later), ops.exp(fade * later) * ops.sin(turn * later)
        real = long_filter(a, across) - long_filter(b, up)
        other = long_filter(a, up) + long_filter(b, across)
        return 2 * (ops.matmul(real, self.read[0]) - ops.matmul(other, self.read[1])) + self.direct * x


def s5_block(width, state):
    """The S5 layer: one shared state, then a gate."""

    def apply(x):
        y = ops.gelu(SharedWaves(state)(layers.LayerNormalization(epsilon=1e-5)(x)), approximate=False)
        return x + y * layers.Dense(width, activation="sigmoid")(y)

    return apply`,
  mega_block: `
@keras.saving.register_keras_serializable()
class FadingAverages(layers.Layer):
    """Several fading averages per channel, added up."""

    def __init__(self, waves, **kwargs):
        super().__init__(**kwargs)
        self.waves = waves

    def build(self, shape):
        size, random = (shape[-1], self.waves), keras.initializers.RandomNormal
        self.pace = self.add_weight(shape=size, initializer=random(stddev=0.2))
        self.damp = self.add_weight(shape=size, initializer=random(stddev=0.2))
        self.write = self.add_weight(shape=size, initializer="zeros")
        self.write.assign(np.random.normal(0, 0.02, size) + 1 - 2 * (np.arange(self.waves) % 2))
        self.read = self.add_weight(shape=size, initializer=random(stddev=1.0))
        self.direct = self.add_weight(shape=(shape[-1],), initializer=random(stddev=1.0))

    def call(self, x):
        new = ops.sigmoid(self.pace)
        keep = 1 - new * ops.sigmoid(self.damp)
        later = ops.reshape(ops.arange(x.shape[1], dtype="float32"), (-1, 1, 1))
        kernel = ops.sum(new * self.write * self.read * ops.exp(later * ops.log(keep)), axis=-1) / self.waves**0.5
        return ops.silu(long_filter(x, kernel) + self.direct * x)


@keras.saving.register_keras_serializable()
class OneHead(layers.Layer):
    """One head of attention whose questions and keys are scaled copies of the same numbers."""

    def build(self, z_shape, v_shape):
        steps, size = z_shape[1:]
        random = keras.initializers.RandomNormal(stddev=0.02)
        self.scale = self.add_weight(shape=(2, size), initializer=random)
        self.shift = self.add_weight(shape=(2, size), initializer="zeros")
        self.near = self.add_weight(shape=(steps,), initializer=random)  # a score for every distance

    def call(self, z, v):
        steps, size = z.shape[1:]
        q, k = (z * self.scale[i] + self.shift[i] for i in range(2))
        apart = np.arange(steps)[:, None] - np.arange(steps)
        scores = ops.matmul(q, ops.transpose(k, (0, 2, 1))) / size**0.5 + ops.take(self.near, np.maximum(apart, 0).astype("int32"), axis=0)
        scores = scores - 1e9 * (apart < 0).astype("float32")  # hide later steps
        return ops.matmul(ops.softmax(scores), v)


def mega_block(width, inner, size, waves, steps):
    """Fading averages, then one head of attention between gates: the Mega layer."""

    def apply(x):
        y = layers.LayerNormalization(epsilon=1e-5)(x)
        parts = layers.Dense(2 * width + size + inner)(FadingAverages(waves)(y))
        mix, z, gate, now = ops.split(parts, [width, width + size, width + size + inner], axis=-1)
        found = OneHead()(ops.silu(z), layers.Dense(inner, activation="silu")(y))
        new = ops.silu(now + layers.Dense(width)(found * ops.silu(gate)))
        return x + ops.sigmoid(mix) * (new - x)

    return apply`,
  floored_memory: `
@keras.saving.register_keras_serializable()
class KeepFloor(layers.Layer):
    """Lift a gate so that it never falls below a learned floor."""

    def __init__(self, floor, **kwargs):
        super().__init__(**kwargs)
        self.floor = floor

    def build(self, shape):
        start = float(np.log(self.floor / (1 - self.floor)))
        self.low = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(start))

    def call(self, keep):
        low = ops.sigmoid(self.low)
        return low + (1 - low) * keep


def floored_memory(width, heads, floor):
    """A gated memory table that always keeps a learned minimum, as in HGRN2."""

    def apply(x):
        steps = x.shape[1]

        def split(t):
            return ops.reshape(t, (-1, steps, heads, width // heads))

        def dense(**kwargs):
            return layers.Dense(width, use_bias=False, **kwargs)

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        keep = dense(activation="sigmoid")(x)
        if floor:
            keep = KeepFloor(floor)(keep)
        ask, keep, new = split(dense(activation="silu")(x)), split(keep), split(dense()(x))
        # What fades makes room for the new.
        memory = run_state(ops.expand_dims(keep, -2), ops.expand_dims(new, -1) * ops.expand_dims(1 - keep, -2))
        found = ops.sum(memory * ops.expand_dims(ask, -2), axis=-1)
        return dense()(layers.RMSNormalization(epsilon=1e-6)(ops.reshape(found, (-1, steps, width))))

    return apply`,
  finch_block: `
@keras.saving.register_keras_serializable()
class FinchMemory(layers.Layer):
    """A table of facts per head. The text decides how fast each channel of it fades."""

    def __init__(self, heads, rank, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.rank = heads, rank

    def build(self, shape):
        width, rank, tiny = shape[-1], self.rank, keras.initializers.RandomUniform(-0.01, 0.01)
        self.blend = self.add_weight(shape=(6, width), initializer=keras.initializers.Constant(0.5))  # how much of the previous step goes into each part
        self.small = self.add_weight(shape=(width, 5 * rank), initializer="zeros")
        self.large = self.add_weight(shape=(5, rank, width), initializer=tiny)
        self.small2 = self.add_weight(shape=(width, 2 * rank), initializer="zeros")
        self.large2 = self.add_weight(shape=(2 * rank, width), initializer=tiny)
        self.fade, self.now = (self.add_weight(shape=(width,), initializer="zeros") for _ in range(2))
        self.fade.assign(np.linspace(-6, -1, width))  # some channels hardly forget at first
        self.now.assign(np.linspace(0.5, 0, width))
        self.dense = [self.add_weight(shape=(width, width), initializer="glorot_uniform") for _ in range(5)]
        self.level = self.add_weight(shape=(width,), initializer="ones")
        self.lean = self.add_weight(shape=(width,), initializer="zeros")

    def call(self, x):
        steps, width = x.shape[1:]

        def split(t):
            return ops.reshape(t, (-1, steps, self.heads, width // self.heads))

        before = previous(x) - x
        hints = ops.split(ops.tanh(ops.matmul(x + before * self.blend[0], self.small)), 5, axis=-1)
        # The text adjusts the five blends.
        fade, k, v, r, gate = (x + before * (self.blend[i + 1] + ops.matmul(hints[i], self.large[i])) for i in range(5))
        fade = self.fade + ops.matmul(ops.tanh(ops.matmul(fade, self.small2)), self.large2)
        r, k, v, gate = (ops.matmul(t, self.dense[i]) for i, t in enumerate((r, k, v, gate)))
        fact = ops.expand_dims(split(v), -1) * ops.expand_dims(split(k), -2)
        memory = run_state(ops.expand_dims(split(ops.exp(-ops.exp(fade))), -2), fact)
        older = ops.reshape(previous(ops.reshape(memory, (-1, steps, width * width // self.heads))), (-1, *memory.shape[1:]))
        now = ops.reshape(self.now, (self.heads, 1, width // self.heads))
        found = ops.sum((older + now * fact) * ops.expand_dims(split(r), -2), axis=-1)
        middle, spread = ops.mean(found, axis=-1, keepdims=True), ops.var(found, axis=-1, keepdims=True)
        found = ops.reshape((found - middle) / ops.sqrt(spread + 64e-5), (-1, steps, width)) * self.level + self.lean
        return ops.matmul(found * ops.silu(gate), self.dense[4])


@keras.saving.register_keras_serializable()
class FinchBlend(layers.Layer):
    """Two blends of each step with the one before it."""

    def build(self, shape):
        self.blend = self.add_weight(shape=(2, shape[-1]), initializer=keras.initializers.Constant(0.5))

    def call(self, x):
        return [x + (previous(x) - x) * self.blend[i] for i in range(2)]


def finch_block(width, heads, inner, rank):
    """A table of facts whose fading depends on the text, then a gated dense part: RWKV-6 (Finch)."""

    def dense(size, **kwargs):
        return layers.Dense(size, use_bias=False, **kwargs)

    def apply(x):
        x = x + FinchMemory(heads, rank)(layers.LayerNormalization(epsilon=1e-5)(x))
        k, r = FinchBlend()(layers.LayerNormalization(epsilon=1e-5)(x))
        return x + dense(width, activation="sigmoid")(r) * dense(width)(ops.square(dense(inner, activation="relu")(k)))

    return apply`,
};
