/** Python for the blocks in memory.ts. */
export const MEMORY_TORCH: Record<string, string> = {
  minimal_rnn: `
class MinimalRNN(nn.Module):
    """A gated state whose gates look only at the current step: minGRU and minLSTM."""

    def __init__(self, width, kind):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.new, self.admit = nn.Linear(width, width), nn.Linear(width, width)
        self.keep = nn.Linear(width, width) if kind == "lstm" else None

    def forward(self, x):
        x = self.norm(x)
        gate = self.admit(x)
        if self.keep is not None:  # two gates, scaled to add up to one
            gate = nn.functional.logsigmoid(gate) - nn.functional.logsigmoid(self.keep(x))
        return run_state(torch.sigmoid(-gate), torch.sigmoid(gate) * self.new(x))`,
  linear_recurrent: `
class LinearRecurrent(nn.Module):
    """A state of complex numbers that fade and turn, then a gated dense layer: the LRU block."""

    def __init__(self, width, state):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        size = torch.empty(state).uniform_(0.5**2, 0.99**2).sqrt()  # how much is left after one step
        self.fade = nn.Parameter(torch.log(-torch.log(size)))
        self.turn = nn.Parameter(torch.log(torch.empty(state).uniform_(0.01, 2 * torch.pi)))
        self.level = nn.Parameter(torch.log(1 - size**2) / 2)  # keeps the state from growing
        self.write = nn.Parameter(torch.randn(2, width, state) * (2 * width) ** -0.5)
        self.read = nn.Parameter(torch.randn(2, state, width) * state**-0.5)
        self.direct = nn.Parameter(torch.randn(width))
        self.out = nn.Linear(width, 2 * width)

    def forward(self, x):
        skip, x = x, self.norm(x)
        later = torch.arange(x.shape[1], device=x.device)[:, None]
        left, angle = torch.exp(-self.fade.exp() * later), self.turn.exp() * later
        across, up = left * angle.cos(), left * angle.sin()  # what is left of one step after each delay
        a, b = (x @ write * self.level.exp() for write in self.write)
        real = long_filter(a, across) - long_filter(b, up)
        other = long_filter(a, up) + long_filter(b, across)
        y = real @ self.read[0] - other @ self.read[1] + self.direct * x
        return skip + nn.functional.glu(self.out(y), dim=-1)`,
  quasi_rnn: `
class QuasiRNN(nn.Module):
    """Filters set the gates of a simple running state, as in QRNN."""

    def __init__(self, width, units, kernel):
        super().__init__()
        self.kernel, self.read = kernel, nn.Conv1d(width, 3 * units, kernel)

    def forward(self, x):
        x = nn.functional.pad(x.transpose(1, 2), (self.kernel - 1, 0))
        new, keep, show = self.read(x).transpose(1, 2).chunk(3, dim=-1)
        keep = keep.sigmoid()
        return show.sigmoid() * run_state(keep, (1 - keep) * new.tanh())`,
  rwkv4: `
class RWKV4Block(nn.Module):
    """A fading weighted average of the past, then a gated dense part, as in RWKV-4."""

    def __init__(self, width, inner):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.blend = nn.Parameter(torch.full((5, width), 0.5))  # how much of the previous step goes into each part
        self.fade = nn.Parameter(torch.linspace(-5, 3, width))  # some channels hardly forget, others do at once
        self.now = nn.Parameter(torch.full((width,), 0.3).log())
        self.key, self.value, self.gate, self.out = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.up, self.down, self.gate2 = nn.Linear(width, inner, bias=False), nn.Linear(inner, width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        y = self.norm1(x)
        k, v, r = y + (previous(y) - y) * self.blend[:3, None, None]
        k, v = self.key(k).clamp(-60, 60), self.value(v)
        weight = torch.cat([k.exp() * v, k.exp()], dim=-1)
        keep = torch.exp(-self.fade.exp()).repeat(2)
        total, count = previous(run_state(keep.expand_as(weight), weight)).chunk(2, dim=-1)
        now = torch.exp(k + self.now)  # the current step has a weight of its own
        x = x + self.out(torch.sigmoid(self.gate(r)) * (total + now * v) / (count + now))

        y = self.norm2(x)
        k, r = y + (previous(y) - y) * self.blend[3:, None, None]
        return x + torch.sigmoid(self.gate2(r)) * self.down(torch.relu(self.up(k)).square())`,
  hungry_hippo: `
class HungryHippo(nn.Module):
    """A short memory and a long one, joined by two multiplications: the H3 layer."""

    def __init__(self, width, waves, shift):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.split, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.recent = nn.Conv1d(width, width, shift, padding=shift - 1, groups=width, bias=False)
        self.pace = nn.Parameter(torch.rand(width) * 4.6 - 6.9)  # log of a step size between 0.001 and 0.1
        self.fade = nn.Parameter(torch.full((width, waves), 0.5).log())
        self.turn = nn.Parameter(torch.pi * torch.arange(waves).float().repeat(width, 1))
        self.read = nn.Parameter(torch.randn(width, waves, 2) * 0.5**0.5)
        self.direct = nn.Parameter(torch.randn(width))

    def forward(self, x):
        steps = x.shape[1]
        ask, key, value = self.split(self.norm(x)).chunk(3, dim=-1)
        y = self.recent(key.transpose(1, 2))[..., :steps].transpose(1, 2) * value
        wave = torch.complex(-self.fade.exp(), self.turn)
        step = wave * self.pace.exp()[:, None]
        read = torch.view_as_complex(self.read) * (step.exp() - 1) / wave
        later = torch.arange(steps, device=x.device)[:, None, None]
        kernel = 2 * (read * (step * later).exp()).sum(dim=-1).real  # what is left of one step after each delay
        return self.out(ask * (long_filter(y, kernel) + self.direct * y))`,
  attention_pooling: `
class AttentionPooling(nn.Module):
    """Score every step, then add them up by score, as in hierarchical attention networks."""

    def __init__(self, width, size):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, size), nn.Tanh(), nn.Linear(size, 1, bias=False))

    def forward(self, x):
        return (self.score(x).softmax(dim=1) * x).sum(dim=1)`,
  product_memory: `
class ProductMemory(nn.Module):
    """Read the best rows of a big table whose keys are pairs of half keys."""

    def __init__(self, width, heads, side, size, read):
        super().__init__()
        self.heads, self.side, self.read = heads, side, read
        self.norm, self.ask = nn.LayerNorm(width), nn.Linear(width, 2 * heads * size)
        self.keys = nn.Parameter(torch.randn(2, heads, side, size) * size**-0.5)
        self.table = nn.Parameter(torch.randn(side * side, width) * width**-0.5)

    def forward(self, x):
        batch, steps, _ = x.shape
        ask = self.ask(self.norm(x)).view(batch, steps, 2, self.heads, -1)
        best, place = torch.einsum("btphs,phks->btphk", ask, self.keys).topk(self.read)
        # The best rows are always pairs of the best halves, so only those need checking.
        score = (best[:, :, 0, :, :, None] + best[:, :, 1, :, None, :]).flatten(-2)
        row = (place[:, :, 0, :, :, None] * self.side + place[:, :, 1, :, None, :]).flatten(-2)
        score, pick = score.topk(self.read)
        found = self.table[row.gather(-1, pick)]
        return (score.softmax(dim=-1).unsqueeze(-1) * found).sum(dim=(2, 3))`,
  maxout: `
class Maxout(nn.Module):
    """Several dense answers per neuron, of which the largest counts."""

    def __init__(self, width, units, pieces):
        super().__init__()
        self.shape, self.dense = (units, pieces), nn.Linear(width, units * pieces)

    def forward(self, x):
        return self.dense(x).unflatten(-1, self.shape).amax(dim=-1)`,
  sine: `
class SineDense(nn.Module):
    """A dense layer that ends in a sine wave, with the starting weights of SIREN."""

    def __init__(self, width, units, speed, first):
        super().__init__()
        self.speed, self.dense = speed, nn.Linear(width, units)
        reach = 1 / width if first else (6 / width) ** 0.5 / speed
        nn.init.uniform_(self.dense.weight, -reach, reach)

    def forward(self, x):
        return torch.sin(self.speed * self.dense(x))`,
  capsules: `
def squash(x):
    """Keep the direction and squeeze the length to between 0 and 1."""
    size = x.square().sum(dim=-1, keepdim=True)
    return x * (size + 1e-9).sqrt() / (1 + size)


class CapsuleRouting(nn.Module):
    """Parts vote for wholes, and votes that agree gain weight, as in CapsNet."""

    def __init__(self, parts, size, wholes, detail, rounds):
        super().__init__()
        self.size, self.rounds = size, rounds
        self.vote = nn.Parameter(torch.randn(parts, wholes, size, detail) * 0.1)

    def forward(self, x):
        parts = squash(x.permute(0, 2, 3, 1).flatten(1).unflatten(1, (-1, self.size)))
        votes = torch.einsum("bpi,pwid->bpwd", parts, self.vote)
        fixed, trust = votes.detach(), votes.new_zeros(votes.shape[:3])
        for _ in range(self.rounds - 1):
            whole = squash((trust.softmax(dim=2).unsqueeze(-1) * fixed).sum(dim=1))
            trust = trust + (fixed * whole.unsqueeze(1)).sum(dim=-1)  # agreeing with the result earns trust
        return squash((trust.softmax(dim=2).unsqueeze(-1) * votes).sum(dim=1))`,
};

export const MEMORY_KERAS: Record<string, string> = {
  minimal_rnn: `
def minimal_rnn(width, kind):
    """A gated state whose gates look only at the current step: minGRU and minLSTM."""

    def apply(x):
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        gate = layers.Dense(width)(x)
        if kind == "lstm":  # two gates, scaled to add up to one
            gate = ops.log_sigmoid(gate) - ops.log_sigmoid(layers.Dense(width)(x))
        return run_state(ops.sigmoid(-gate), ops.sigmoid(gate) * layers.Dense(width)(x))

    return apply`,
  linear_recurrent: `
@keras.saving.register_keras_serializable()
class ComplexState(layers.Layer):
    """A state of complex numbers that fade and turn, each at its own speed."""

    def __init__(self, state, **kwargs):
        super().__init__(**kwargs)
        self.state = state

    def build(self, shape):
        width, state, random = shape[-1], self.state, keras.initializers.RandomNormal
        size = np.random.uniform(0.5**2, 0.99**2, state) ** 0.5  # how much is left after one step
        self.fade, self.turn, self.level = (self.add_weight(shape=(state,), initializer="zeros") for _ in range(3))
        self.fade.assign(np.log(-np.log(size)))
        self.turn.assign(np.log(np.random.uniform(0.01, 2 * np.pi, state)))
        self.level.assign(np.log(1 - size**2) / 2)  # keeps the state from growing
        self.write = self.add_weight(shape=(2, width, state), initializer=random(stddev=(2 * width) ** -0.5))
        self.read = self.add_weight(shape=(2, state, width), initializer=random(stddev=state**-0.5))
        self.direct = self.add_weight(shape=(width,), initializer=random(stddev=1.0))

    def call(self, x):
        later = ops.reshape(ops.arange(x.shape[1], dtype="float32"), (-1, 1))
        left, angle = ops.exp(-ops.exp(self.fade) * later), ops.exp(self.turn) * later
        across, up = left * ops.cos(angle), left * ops.sin(angle)  # what is left of one step after each delay
        a, b = (ops.matmul(x, self.write[i]) * ops.exp(self.level) for i in range(2))
        real = long_filter(a, across) - long_filter(b, up)
        other = long_filter(a, up) + long_filter(b, across)
        return ops.matmul(real, self.read[0]) - ops.matmul(other, self.read[1]) + self.direct * x


def linear_recurrent(width, state):
    """The LRU block: a turning state, then a gated dense layer."""

    def apply(x):
        y = ComplexState(state)(layers.LayerNormalization(epsilon=1e-5)(x))
        value, gate = ops.split(layers.Dense(2 * width)(y), 2, axis=-1)
        return x + value * ops.sigmoid(gate)

    return apply`,
  quasi_rnn: `
def quasi_rnn(width, units, kernel):
    """Filters set the gates of a simple running state, as in QRNN."""

    def apply(x):
        new, keep, show = ops.split(layers.Conv1D(3 * units, kernel, padding="causal")(x), 3, axis=-1)
        keep = ops.sigmoid(keep)
        return ops.sigmoid(show) * run_state(keep, (1 - keep) * ops.tanh(new))

    return apply`,
  rwkv4: `
@keras.saving.register_keras_serializable()
class PreviousBlend(layers.Layer):
    """Several blends of each step with the one before it."""

    def __init__(self, count, **kwargs):
        super().__init__(**kwargs)
        self.count = count

    def build(self, shape):
        self.blend = self.add_weight(shape=(self.count, shape[-1]), initializer=keras.initializers.Constant(0.5))

    def call(self, x):
        return [x + (previous(x) - x) * self.blend[i] for i in range(self.count)]


@keras.saving.register_keras_serializable()
class FadingAverage(layers.Layer):
    """The average of all values so far, weighted by their keys and by how long ago they came."""

    def build(self, k_shape, v_shape):
        width = k_shape[-1]
        self.fade = self.add_weight(shape=(width,), initializer="zeros")
        self.fade.assign(np.linspace(-5, 3, width))  # some channels hardly forget, others do at once
        self.now = self.add_weight(shape=(width,), initializer=keras.initializers.Constant(np.log(0.3)))

    def call(self, k, v):
        k = ops.clip(k, -60, 60)
        weight = ops.concatenate([ops.exp(k) * v, ops.exp(k)], axis=-1)
        keep = ops.tile(ops.exp(-ops.exp(self.fade)), 2) * ops.ones_like(weight)
        total, count = ops.split(previous(run_state(keep, weight)), 2, axis=-1)
        now = ops.exp(k + self.now)  # the current step has a weight of its own
        return (total + now * v) / (count + now)


def rwkv4_block(width, inner):
    """A fading weighted average of the past, then a gated dense part, as in RWKV-4."""

    def dense(size, **kwargs):
        return layers.Dense(size, use_bias=False, **kwargs)

    def apply(x):
        k, v, r = PreviousBlend(3)(layers.LayerNormalization(epsilon=1e-5)(x))
        found = FadingAverage()(dense(width)(k), dense(width)(v))
        x = x + dense(width)(dense(width, activation="sigmoid")(r) * found)
        k, r = PreviousBlend(2)(layers.LayerNormalization(epsilon=1e-5)(x))
        return x + dense(width, activation="sigmoid")(r) * dense(width)(ops.square(dense(inner, activation="relu")(k)))

    return apply`,
  hungry_hippo: `
@keras.saving.register_keras_serializable()
class LongWaves(layers.Layer):
    """Remember the past as a mix of fading waves, a set for every channel."""

    def __init__(self, waves, **kwargs):
        super().__init__(**kwargs)
        self.waves = waves

    def build(self, shape):
        width, random = shape[-1], keras.initializers.RandomNormal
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


def hungry_hippo(width, waves, shift):
    """A short memory and a long one, joined by two multiplications: the H3 layer."""

    def apply(x):
        x = layers.Dense(3 * width, use_bias=False)(layers.LayerNormalization(epsilon=1e-5)(x))
        ask, key, value = ops.split(x, 3, axis=-1)
        recent = layers.DepthwiseConv1D(shift, use_bias=False)(layers.ZeroPadding1D((shift - 1, 0))(key))
        return layers.Dense(width, use_bias=False)(ask * LongWaves(waves)(recent * value))

    return apply`,
  attention_pooling: `
def attention_pooling(width, size):
    """Score every step, then add them up by score, as in hierarchical attention networks."""

    def apply(x):
        score = layers.Dense(1, use_bias=False)(layers.Dense(size, activation="tanh")(x))
        return ops.sum(ops.softmax(score, axis=1) * x, axis=1)

    return apply`,
  product_memory: `
@keras.saving.register_keras_serializable()
class PairTable(layers.Layer):
    """Read the best rows of a big table whose keys are pairs of half keys."""

    def __init__(self, width, heads, side, size, read, **kwargs):
        super().__init__(**kwargs)
        self.width, self.heads, self.side, self.size, self.read = width, heads, side, size, read

    def build(self, shape):
        random = keras.initializers.RandomNormal
        self.keys = self.add_weight(shape=(2, self.heads, self.side, self.size), initializer=random(stddev=self.size**-0.5))
        self.table = self.add_weight(shape=(self.side**2, self.width), initializer=random(stddev=self.width**-0.5))

    def call(self, ask):
        shape = (-1, ask.shape[1], self.heads, self.read**2)
        ask = ops.reshape(ask, (-1, ask.shape[1], 2, self.heads, self.size))
        best, place = ops.top_k(ops.einsum("btphs,phks->btphk", ask, self.keys), self.read)
        # The best rows are always pairs of the best halves, so only those need checking.
        score = ops.reshape(best[:, :, 0, :, :, None] + best[:, :, 1, :, None, :], shape)
        row = ops.reshape(place[:, :, 0, :, :, None] * self.side + place[:, :, 1, :, None, :], shape)
        score, pick = ops.top_k(score, self.read)
        found = ops.take(self.table, ops.take_along_axis(row, pick, axis=-1), axis=0)
        return ops.sum(ops.softmax(score, axis=-1)[..., None] * found, axis=(2, 3))


def product_memory(width, heads, side, size, read):
    def apply(x):
        ask = layers.Dense(2 * heads * size)(layers.LayerNormalization(epsilon=1e-5)(x))
        return PairTable(width, heads, side, size, read)(ask)

    return apply`,
  maxout: `
def maxout(width, units, pieces):
    """Several dense answers per neuron, of which the largest counts."""

    def apply(x):
        x = layers.Dense(units * pieces)(x)
        return ops.max(ops.reshape(x, (-1, *x.shape[1:-1], units, pieces)), axis=-1)

    return apply`,
  sine: `
def sine_dense(width, units, speed, first):
    """A dense layer that ends in a sine wave, with the starting weights of SIREN."""
    reach = 1 / width if first else (6 / width) ** 0.5 / speed
    start, lean = (keras.initializers.RandomUniform(-r, r) for r in (reach, width**-0.5))
    dense = layers.Dense(units, kernel_initializer=start, bias_initializer=lean)
    return lambda x: ops.sin(speed * dense(x))`,
  capsules: `
def squash(x):
    """Keep the direction and squeeze the length to between 0 and 1."""
    size = ops.sum(ops.square(x), axis=-1, keepdims=True)
    return x * ops.sqrt(size + 1e-9) / (1 + size)


@keras.saving.register_keras_serializable()
class CapsuleRouting(layers.Layer):
    """Parts vote for wholes, and votes that agree gain weight, as in CapsNet."""

    def __init__(self, parts, size, wholes, detail, rounds, **kwargs):
        super().__init__(**kwargs)
        self.parts, self.size, self.wholes, self.detail, self.rounds = parts, size, wholes, detail, rounds

    def build(self, shape):
        start = keras.initializers.RandomNormal(stddev=0.1)
        self.vote = self.add_weight(shape=(self.parts, self.wholes, self.size, self.detail), initializer=start)

    def call(self, x):
        parts = squash(ops.reshape(x, (-1, self.parts, self.size)))
        votes = ops.einsum("bpi,pwid->bpwd", parts, self.vote)
        fixed = ops.stop_gradient(votes)
        trust = ops.zeros_like(fixed[..., 0])
        for _ in range(self.rounds - 1):
            whole = squash(ops.sum(ops.softmax(trust, axis=2)[..., None] * fixed, axis=1))
            trust = trust + ops.sum(fixed * whole[:, None], axis=-1)  # agreeing with the result earns trust
        return squash(ops.sum(ops.softmax(trust, axis=2)[..., None] * votes, axis=1))`,
};
