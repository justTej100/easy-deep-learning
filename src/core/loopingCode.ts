/** Python for the blocks in looping.ts. */
export const LOOPING_TORCH: Record<string, string> = {
  dynamic_tanh: `
class DynamicTanh(nn.Module):
    """Stands in for a norm: an S-shaped curve with a learned steepness (DyT)."""

    def __init__(self, width, start):
        super().__init__()
        self.steep = nn.Parameter(torch.tensor([float(start)]))
        self.scale = nn.Parameter(torch.ones(width))
        self.shift = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.scale * torch.tanh(self.steep * x) + self.shift`,
  tanh_transformer: `
class TanhTransformer(nn.Module):
    """A Llama layer with Dynamic Tanh in place of both norms."""

    def __init__(self, width, heads, inner, start):
        super().__init__()
        self.look = nn.Sequential(DynamicTanh(width, start), RotaryAttention(width, heads, groups=heads, rotary=True, gate=False, before=False))
        self.think = nn.Sequential(DynamicTanh(width, start), FeedForward(width, inner, "swiglu", before=False))

    def forward(self, x):
        x = x + self.look(x)
        return x + self.think(x)`,
  recursions: `
class RoutedLayer(nn.Module):
    """A Llama layer that is told which steps it may look at."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.look = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.think = FeedForward(width, inner, "swiglu")

    def forward(self, x, seen):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.look(self.norm(x)).chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=seen)
        x = x + self.out(found.transpose(1, 2).reshape(batch, steps, width))
        return x + self.think(x)


class MixtureOfRecursions(nn.Module):
    """The same layers run several times, and a router picks how many rounds each step gets.

    At this size it is simplest to run every step and keep the old value of those that are done.
    Large models skip them, which is where the speed comes from.
    """

    def __init__(self, width, rounds, layers, heads, inner):
        super().__init__()
        self.rounds = rounds
        self.router = nn.Linear(width, rounds)
        self.layers = nn.ModuleList(RoutedLayer(width, heads, inner) for _ in range(layers))

    def forward(self, x):
        start, steps = x, x.shape[1]
        share = self.router(x).softmax(dim=-1)
        final = share.argmax(dim=-1)  # the last round of each step
        past = torch.ones(steps, steps, dtype=torch.bool, device=x.device).tril()
        own = torch.eye(steps, dtype=torch.bool, device=x.device)
        for r in range(self.rounds):  # same weights every round
            active = final >= r
            seen = (past & active[:, None, None, :]) | own  # earlier steps that are still active
            y = x
            for layer in self.layers:
                y = layer(y, seen)
            y = share[..., r : r + 1] * y  # this is how the router learns
            y = torch.where((final == r)[..., None], y + start, y)
            x = torch.where(active[..., None], y, x)
        return x`,
  thought_machine: `
class PrivateLinear(nn.Module):
    """A dense layer for every neuron, each with its own weights."""

    def __init__(self, neurons, size, out):
        super().__init__()
        reach = (size + out) ** -0.5
        self.weight = nn.Parameter(torch.empty(neurons, size, out).uniform_(-reach, reach))
        self.bias = nn.Parameter(torch.zeros(neurons, out))

    def forward(self, x):
        return torch.einsum("bni,nio->bno", x, self.weight) + self.bias


class ThoughtMachine(nn.Module):
    """Neurons that think for several ticks; the answer is which of them fire together (CTM)."""

    def __init__(self, features, ticks, neurons, memory, pairs, width, heads):
        super().__init__()
        self.ticks = ticks
        self.facts = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width))
        self.query = nn.Linear(pairs, width)
        self.look = nn.MultiheadAttention(width, heads, batch_first=True)
        self.synapses = nn.Sequential(nn.Linear(width + neurons, 2 * neurons), nn.GLU(), nn.LayerNorm(neurons))
        self.private = nn.Sequential(PrivateLinear(neurons, memory, 16), nn.GLU(), PrivateLinear(neurons, 8, 2), nn.GLU())
        self.first_state = nn.Parameter(torch.empty(neurons).uniform_(-1, 1) * neurons**-0.5)
        self.first_trace = nn.Parameter(torch.empty(neurons, memory).uniform_(-1, 1) * (neurons + memory) ** -0.5)
        self.fade = nn.Parameter(torch.zeros(2, pairs))  # how fast each pair forgets: one row to look, one to answer
        self.register_buffer("chosen", torch.randint(neurons, (2, 2, pairs)))  # random pairs of neurons

    def forward(self, x):
        facts = self.facts(x)
        state = self.first_state.expand(len(x), -1)
        trace = self.first_trace.expand(len(x), -1, -1)
        self.fade.data.clamp_(0, 15)  # nothing may grow with time
        keep = torch.exp(-self.fade)
        together, count = 0, 0
        for tick in range(self.ticks + 1):
            # How much have the two neurons of each pair fired together so far?
            together = keep * together + state[:, self.chosen[0]] * state[:, self.chosen[1]]
            count = keep * count + 1
            to_look, to_answer = (together / count**0.5).unbind(dim=1)
            if tick == self.ticks:
                return to_answer
            found = self.look(self.query(to_look)[:, None], facts, facts, need_weights=False)[0][:, 0]
            signal = self.synapses(torch.cat([found, state], dim=-1))
            trace = torch.cat([trace[:, :, 1:], signal[..., None]], dim=-1)  # each neuron remembers its last signals
            state = self.private(trace)[..., 0]`,
};

export const LOOPING_KERAS: Record<string, string> = {
  dynamic_tanh: `
@keras.saving.register_keras_serializable()
class DynamicTanh(layers.Layer):
    """Stands in for a norm: an S-shaped curve with a learned steepness (DyT)."""

    def __init__(self, start, **kwargs):
        super().__init__(**kwargs)
        self.start = start

    def build(self, shape):
        self.steep = self.add_weight(shape=(1,), initializer=keras.initializers.Constant(self.start))
        self.scale = self.add_weight(shape=(shape[-1],), initializer="ones")
        self.shift = self.add_weight(shape=(shape[-1],), initializer="zeros")

    def call(self, x):
        return self.scale * ops.tanh(self.steep * x) + self.shift`,
  tanh_transformer: `
def tanh_transformer(width, heads, inner, start):
    """A Llama layer with Dynamic Tanh in place of both norms."""

    def apply(x):
        x = x + rotary_attention(width, heads, groups=heads, rotary=True, gate=False, before=False)(DynamicTanh(start)(x))
        return x + feed_forward(width, inner, "swiglu", before=False)(DynamicTanh(start)(x))

    return apply`,
  recursions: `
def routed_layer(width, heads, inner):
    """A Llama layer that is told which steps it may look at."""

    def apply(x, seen):
        steps = x.shape[1]

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3))

        q, k, v = ops.split(layers.Dense(3 * width, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x)), 3, axis=-1)
        q, k, v = rotate(split(q)), rotate(split(k)), split(v)
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / (width // heads) ** 0.5
        found = ops.matmul(ops.softmax(scores - 1e9 * (1 - seen)), v)
        x = x + layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))
        return x + feed_forward(width, inner, "swiglu")(x)

    return apply


def mixture_of_recursions(width, rounds, layers, heads, inner):
    """The same layers run several times, and a router picks how many rounds each step gets.

    At this size it is simplest to run every step and keep the old value of those that are done.
    Large models skip them, which is where the speed comes from.
    """

    def apply(x):
        steps = x.shape[1]
        begin, mask = keras.Input((steps, width)), keras.Input((1, steps, steps))
        y = begin
        for _ in range(layers):
            y = routed_layer(width, heads, inner)(y, mask)
        block = keras.Model([begin, mask], y)

        start = x
        share = keras.layers.Dense(rounds, activation="softmax")(x)
        final = ops.argmax(share, axis=-1)  # the last round of each step
        past, own = np.tril(np.ones((steps, steps), "float32")), np.eye(steps, dtype="float32")
        for r in range(rounds):  # same weights every round
            active = ops.cast(final >= r, "float32")
            seen = ops.maximum(ops.reshape(active, (-1, 1, 1, steps)) * past, own)  # earlier steps that are still active
            y = share[..., r : r + 1] * block([x, seen])  # this is how the router learns
            y = y + ops.expand_dims(ops.cast(ops.equal(final, r), "float32"), -1) * start
            active = ops.expand_dims(active, -1)
            x = active * y + (1 - active) * x
        return x

    return apply`,
  thought_machine: `
@keras.saving.register_keras_serializable()
class PrivateLinear(layers.Layer):
    """A dense layer for every neuron, each with its own weights."""

    def __init__(self, out, **kwargs):
        super().__init__(**kwargs)
        self.out = out

    def build(self, shape):
        reach = (shape[-1] + self.out) ** -0.5
        self.kernel = self.add_weight(shape=(shape[1], shape[-1], self.out), initializer=keras.initializers.RandomUniform(-reach, reach))
        self.bias = self.add_weight(shape=(shape[1], self.out), initializer="zeros")

    def call(self, x):
        return ops.einsum("bni,nio->bno", x, self.kernel) + self.bias


@keras.saving.register_keras_serializable()
class ThoughtMachine(layers.Layer):
    """Neurons that think for several ticks; the answer is which of them fire together (CTM)."""

    def __init__(self, ticks, neurons, memory, pairs, width, heads, **kwargs):
        super().__init__(**kwargs)
        self.ticks, self.neurons, self.memory, self.pairs, self.width = ticks, neurons, memory, pairs, width
        self.facts, self.facts_norm = layers.Dense(width), layers.LayerNormalization(epsilon=1e-5)
        self.query = layers.Dense(width)
        self.look = layers.MultiHeadAttention(heads, width // heads)
        self.synapses, self.synapses_norm = layers.Dense(2 * neurons), layers.LayerNormalization(epsilon=1e-5)
        self.private_in, self.private_out = PrivateLinear(16), PrivateLinear(2)
        self.chosen = np.random.default_rng(0).integers(0, neurons, (2, 2 * pairs))  # random pairs of neurons

    def build(self, shape):
        neurons, memory, width = self.neurons, self.memory, self.width
        self.facts.build(shape)
        self.facts_norm.build((None, shape[1], width))
        self.query.build((None, self.pairs))
        self.look.build((None, 1, width), (None, shape[1], width))
        self.synapses.build((None, width + neurons))
        self.synapses_norm.build((None, neurons))
        self.private_in.build((None, neurons, memory))
        self.private_out.build((None, neurons, 8))
        small, smaller = neurons**-0.5, (neurons + memory) ** -0.5
        self.first_state = self.add_weight(shape=(neurons,), initializer=keras.initializers.RandomUniform(-small, small))
        self.first_trace = self.add_weight(shape=(neurons, memory), initializer=keras.initializers.RandomUniform(-smaller, smaller))
        self.fade = self.add_weight(shape=(2, self.pairs), initializer="zeros", constraint="non_neg")  # how fast each pair forgets: one row to look, one to answer

    def call(self, x):
        facts = self.facts_norm(self.facts(x))
        state = self.first_state + ops.zeros_like(facts[:, 0, :1])  # one copy for each example
        trace = self.first_trace + ops.zeros_like(facts[:, :1, :1])
        keep = ops.exp(-self.fade)
        together, count = 0.0, 0.0
        for tick in range(self.ticks + 1):
            # How much have the two neurons of each pair fired together so far?
            both = ops.take(state, self.chosen[0], axis=1) * ops.take(state, self.chosen[1], axis=1)
            together = keep * together + ops.reshape(both, (-1, 2, self.pairs))
            count = keep * count + 1
            level = together / ops.sqrt(count)
            if tick == self.ticks:
                return level[:, 1]
            found = self.look(ops.expand_dims(self.query(level[:, 0]), 1), facts)[:, 0]
            signal = self.synapses_norm(ops.glu(self.synapses(ops.concatenate([found, state], axis=-1))))
            trace = ops.concatenate([trace[:, :, 1:], ops.expand_dims(signal, -1)], axis=-1)  # each neuron remembers its last signals
            state = ops.glu(self.private_out(ops.glu(self.private_in(trace))))[..., 0]`,
};
