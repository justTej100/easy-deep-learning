/** Python for the blocks in recurrent.ts. */
export const RECURRENT_TORCH: Record<string, string> = {
  headwise_lstm: `
class HeadwiseLSTM(nn.Module):
    """An LSTM with a table per head for a memory, computed for all steps at once, as in xLSTM 7B."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.norm = heads, nn.RMSNorm(width, eps=1e-6)
        self.ask, self.key = nn.Linear(width, width // 2, bias=False), nn.Linear(width, width // 2, bias=False)
        self.value, self.show, self.out = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.write, self.keep = nn.Linear(width, heads), nn.Linear(width, heads)
        self.level = nn.Parameter(torch.ones(width))
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.keep.weight)
        nn.init.constant_(self.write.bias, -10)
        with torch.no_grad():
            self.keep.bias.copy_(torch.linspace(3, 6, heads))  # start by remembering nearly everything

    def forward(self, x):
        batch, steps, _ = x.shape

        def split(t):
            return t.view(batch, steps, self.heads, -1).transpose(1, 2)

        x = self.norm(x)
        write, keep = (15 * torch.tanh(gate(x) / 15) for gate in (self.write, self.keep))  # no gate gets past 15
        write, keep = split(write), split(nn.functional.logsigmoid(keep)).cumsum(dim=2)

        # How much of what was written at one step is left at a later one, as a log so it cannot overflow.
        later = torch.ones(steps, steps, dtype=torch.bool, device=x.device).triu(1)
        left = (keep - keep.transpose(-1, -2) + write.transpose(-1, -2)).masked_fill(later, float("-inf"))
        most = left.amax(dim=-1, keepdim=True).detach()
        q, k, v = split(self.ask(x)), split(self.key(x)), split(self.value(x))
        match = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 * (left - most).exp()
        found = match @ v / torch.maximum(match.sum(dim=-1, keepdim=True).abs(), (-most).exp())
        found = nn.functional.layer_norm(found, (found.shape[-1],), eps=1e-6).transpose(1, 2).reshape(batch, steps, -1)
        return self.out(torch.sigmoid(self.show(x)) * self.level * found)`,
  attentive_sru: `
class AttentiveSRU(nn.Module):
    """A light running state that is fed by attention over earlier steps: the SRU++ layer."""

    def __init__(self, width, inner, attend=True):
        super().__init__()
        self.ask, self.norm = nn.Linear(width, inner, bias=False), nn.LayerNorm(inner)
        self.pair = nn.Linear(inner, 2 * inner, bias=False) if attend else None
        self.level = nn.Parameter(torch.zeros(1)) if attend else None  # attention joins in slowly
        self.out = nn.Linear(inner, 3 * width, bias=False)
        self.look = nn.Parameter(torch.randn(2, width) * 0.1)  # how the gates see the state
        self.lean = nn.Parameter(torch.zeros(2, width))

    def forward(self, x):
        q = self.ask(x)
        if self.pair is not None:
            k, v = self.pair(q).chunk(2, dim=-1)
            q = q + self.level * nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        new, keep, show = self.out(self.norm(q)).chunk(3, dim=-1)
        state, seen = torch.zeros_like(x[:, 0]), []
        for t in range(x.shape[1]):
            f = torch.sigmoid(keep[:, t] + self.look[0] * state + self.lean[0])
            r = torch.sigmoid(show[:, t] + self.look[1] * state + self.lean[1])
            state = f * state + (1 - f) * new[:, t]
            seen.append(r * state + (1 - r) * x[:, t])  # part state, part input
        return torch.stack(seen, dim=1)`,
  oscillator_bank: `
class OscillatorBank(nn.Module):
    """Springs that every step pushes, solved with the implicit scheme, then a gate: the LinOSS block."""

    def __init__(self, width, state):
        super().__init__()
        self.norm = nn.BatchNorm1d(width, affine=False)
        self.stiff, self.pace = nn.Parameter(torch.rand(state)), nn.Parameter(torch.rand(state))
        self.push = nn.Parameter((2 * torch.rand(2, width, state) - 1) * width**-0.5)
        self.read = nn.Parameter((2 * torch.rand(2, state, width) - 1) * state**-0.5)
        self.direct = nn.Parameter(torch.randn(width))
        self.value, self.gate = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        skip, x = x, self.norm(x.transpose(1, 2)).transpose(1, 2)
        step, root = torch.sigmoid(self.pace), torch.sqrt(torch.relu(self.stiff) + 1e-6)
        later = torch.arange(1, x.shape[1] + 1, device=x.device)[:, None]
        turn = step * root
        # Where a spring is some steps after a push: it swings, and each step takes away some of the force.
        swing = step * torch.exp(-later / 2 * torch.log1p(turn**2)) * torch.sin(later * torch.atan(turn)) / root
        real, other = (long_filter(x @ push, swing) for push in self.push)
        y = nn.functional.gelu(real @ self.read[0] - other @ self.read[1] + self.direct * x)
        return skip + self.value(y) * torch.sigmoid(self.gate(y))`,
  closed_form: `
class ClosedFormRNN(nn.Module):
    """Two proposals for the next state, blended by a gate that knows the time passed: the CfC cell."""

    def __init__(self, width, units, inner, gap):
        super().__init__()
        self.units, self.gap = units, gap
        self.mix, self.heads = nn.Linear(width + units, inner), nn.Linear(inner, 4 * units)

    def forward(self, x):
        state, seen = x.new_zeros(x.shape[0], self.units), []
        for now in x.unbind(1):
            shared = nn.functional.silu(self.mix(torch.cat([now, state], dim=-1)))
            first, second, pace, shift = self.heads(shared).chunk(4, dim=-1)
            gate = torch.sigmoid(pace * self.gap + shift)
            state = (1 - gate) * first.tanh() + gate * second.tanh()
            seen.append(state)
        return torch.stack(seen, dim=1)`,
};

export const RECURRENT_KERAS: Record<string, string> = {
  headwise_lstm: `
def headwise_lstm(width, heads):
    """An LSTM with a table per head for a memory, computed for all steps at once, as in xLSTM 7B."""

    def turn(t):
        return ops.transpose(t, (0, 1, 3, 2))

    def dense(size, **kwargs):
        return layers.Dense(size, use_bias=False, **kwargs)

    def apply(x):
        steps = x.shape[1]

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, steps, heads, t.shape[-1] // heads)), (0, 2, 1, 3))

        def cap(t):  # no gate gets past 15
            return 15 * ops.tanh(t / 15)

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        write = split(cap(layers.Dense(heads, kernel_initializer="zeros", bias_initializer=keras.initializers.Constant(-10))(x)))
        keep = layers.Dense(heads, kernel_initializer="zeros")(x) + np.linspace(3, 6, heads, dtype="float32")  # remembers nearly everything at first
        keep = ops.cumsum(split(ops.log_sigmoid(cap(keep))), axis=2)

        # How much of what was written at one step is left at a later one, as a log so it cannot overflow.
        left = keep - turn(keep) + turn(write) - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)
        most = ops.stop_gradient(ops.max(left, axis=-1, keepdims=True))
        q, k, v = split(dense(width // 2)(x)), split(dense(width // 2)(x)), split(dense(width)(x))
        match = ops.matmul(q, turn(k)) / (width // 2 // heads) ** 0.5 * ops.exp(left - most)
        found = ops.matmul(match, v) / ops.maximum(ops.abs(ops.sum(match, axis=-1, keepdims=True)), ops.exp(-most))
        found = layers.LayerNormalization(epsilon=1e-6, center=False, scale=False)(found)
        found = ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width))
        found = layers.EinsumDense("bti,i->bti", output_shape=(steps, width), kernel_initializer="ones")(found)  # one learned number per channel
        return dense(width)(dense(width, activation="sigmoid")(x) * found)

    return apply`,
  attentive_sru: `
@keras.saving.register_keras_serializable()
class GentleStart(layers.Layer):
    """Multiply by one learned number that starts at zero."""

    def build(self, shape):
        self.level = self.add_weight(shape=(1,), initializer="zeros")

    def call(self, x):
        return x * self.level


@keras.saving.register_keras_serializable()
class LightCell(layers.Layer):
    """One step of an SRU: fade the state, add to it, and mix it with the input."""

    def __init__(self, width, **kwargs):
        super().__init__(**kwargs)
        self.width = self.state_size = self.output_size = width

    def build(self, shape):
        self.look = self.add_weight(shape=(2, self.width), initializer=keras.initializers.RandomNormal(stddev=0.1))
        self.lean = self.add_weight(shape=(2, self.width), initializer="zeros")

    def call(self, inputs, states):
        state = states[0]
        new, keep, show, x = ops.split(inputs, 4, axis=-1)
        f = ops.sigmoid(keep + self.look[0] * state + self.lean[0])
        r = ops.sigmoid(show + self.look[1] * state + self.lean[1])
        state = f * state + (1 - f) * new
        return r * state + (1 - r) * x, [state]  # part state, part input


def attentive_sru(width, inner, attend=True):
    """A light running state that is fed by attention over earlier steps: the SRU++ layer."""

    def apply(x):
        steps = x.shape[1]
        q = layers.Dense(inner, use_bias=False)(x)
        if attend:
            k, v = ops.split(layers.Dense(2 * inner, use_bias=False)(q), 2, axis=-1)
            score = ops.matmul(q, ops.transpose(k, (0, 2, 1))) / inner**0.5
            score = ops.softmax(score - 1e9 * ops.triu(ops.ones((steps, steps)), k=1), axis=-1)
            q = q + GentleStart()(ops.matmul(score, v))  # attention joins in slowly
        parts = layers.Dense(3 * width, use_bias=False)(layers.LayerNormalization(epsilon=1e-5)(q))
        return layers.RNN(LightCell(width), return_sequences=True)(ops.concatenate([parts, x], axis=-1))

    return apply`,
  oscillator_bank: `
@keras.saving.register_keras_serializable()
class Springs(layers.Layer):
    """Springs that every step pushes, solved with the implicit scheme of LinOSS."""

    def __init__(self, state, **kwargs):
        super().__init__(**kwargs)
        self.state = state

    def build(self, shape):
        width, state, random = shape[-1], self.state, keras.initializers.RandomUniform
        self.stiff = self.add_weight(shape=(state,), initializer=random(0.0, 1.0))
        self.pace = self.add_weight(shape=(state,), initializer=random(0.0, 1.0))
        self.push = self.add_weight(shape=(2, width, state), initializer=random(-(width**-0.5), width**-0.5))
        self.read = self.add_weight(shape=(2, state, width), initializer=random(-(state**-0.5), state**-0.5))
        self.direct = self.add_weight(shape=(width,), initializer=keras.initializers.RandomNormal(stddev=1.0))

    def call(self, x):
        step, root = ops.sigmoid(self.pace), ops.sqrt(ops.relu(self.stiff) + 1e-6)
        later = ops.reshape(ops.arange(1, x.shape[1] + 1, dtype="float32"), (-1, 1))
        turn = step * root
        # Where a spring is some steps after a push: it swings, and each step takes away some of the force.
        swing = step * ops.exp(-later / 2 * ops.log1p(turn**2)) * ops.sin(later * ops.arctan(turn)) / root
        real, other = (long_filter(ops.matmul(x, self.push[i]), swing) for i in range(2))
        return ops.matmul(real, self.read[0]) - ops.matmul(other, self.read[1]) + self.direct * x


def oscillator_bank(width, state):
    """The LinOSS block: normalize, let the springs swing, then a gate."""

    def apply(x):
        y = layers.BatchNormalization(momentum=0.9, epsilon=1e-5, center=False, scale=False)(x)
        y = ops.gelu(Springs(state)(y), approximate=False)
        return x + layers.Dense(width)(y) * layers.Dense(width, activation="sigmoid")(y)

    return apply`,
  closed_form: `
@keras.saving.register_keras_serializable()
class ClosedFormCell(layers.Layer):
    """Two proposals for the next state, blended by a gate that knows the time passed."""

    def __init__(self, units, inner, gap, **kwargs):
        super().__init__(**kwargs)
        self.units, self.inner, self.gap = units, inner, gap
        self.state_size = self.output_size = units
        self.mix, self.heads = layers.Dense(inner, activation="silu"), layers.Dense(4 * units)

    def build(self, shape):
        self.mix.build((None, shape[-1] + self.units))
        self.heads.build((None, self.inner))

    def call(self, inputs, states):
        shared = self.mix(ops.concatenate([inputs, states[0]], axis=-1))
        first, second, pace, shift = ops.split(self.heads(shared), 4, axis=-1)
        gate = ops.sigmoid(pace * self.gap + shift)
        state = (1 - gate) * ops.tanh(first) + gate * ops.tanh(second)
        return state, [state]


def closed_form_rnn(width, units, inner, gap):
    """The CfC cell, run over all steps."""
    return layers.RNN(ClosedFormCell(units, inner, gap), return_sequences=True)`,
};
