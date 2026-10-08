/** Python for the blocks in longterm.ts. */
export const LONGTERM_TORCH: Record<string, string> = {
  transformer_xl: `
class TransformerXLBlock(nn.Module):
    """Attention over this segment and the last one, by distance instead of position, then a dense part."""

    def __init__(self, width, heads, inner, segment):
        super().__init__()
        self.heads, self.segment = heads, segment
        self.look, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.distance = nn.Linear(width, width, bias=False)
        self.lean = nn.Parameter(torch.randn(2, heads, 1, width // heads) * 0.02)  # u and v in the paper
        self.dense = nn.Sequential(nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.look(x).chunk(3, dim=-1))
        now = torch.arange(steps, device=x.device)
        wave = now[:, None] * 10000.0 ** (-torch.arange(0, width, 2, device=x.device) / width)
        far = self.distance(torch.cat([wave.sin(), wave.cos()], dim=-1)).view(steps, self.heads, -1)
        age = now[:, None] - now
        # Does the word fit, and does the distance fit?
        fit = (q + self.lean[0]) @ k.transpose(-1, -2) + torch.einsum("bhis,ijhs->bhij", q + self.lean[1], far[age.clamp(min=0)])
        part = now // self.segment
        hidden = (age < 0) | (part[:, None] - part > 1)
        found = (fit * k.shape[-1] ** -0.5).masked_fill(hidden, float("-inf")).softmax(dim=-1) @ v
        x = self.norm1(x + self.out(found.transpose(1, 2).reshape(batch, steps, width)))
        return self.norm2(x + self.dense(x))`,
  infini: `
class InfiniAttention(nn.Module):
    """Exact attention within a segment, blended with a fixed-size memory of all segments before."""

    def __init__(self, width, heads, segment, delta):
        super().__init__()
        self.heads, self.segment, self.delta = heads, segment, delta
        self.norm = nn.LayerNorm(width)
        self.look, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(heads, 1, 1))

    def forward(self, x):
        batch, steps, width = x.shape
        looks = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.look(self.norm(x)).chunk(3, dim=-1))
        memory = x.new_zeros(batch, self.heads, width // self.heads, width // self.heads)
        total = x.new_zeros(batch, self.heads, width // self.heads, 1)
        gate, answers = self.gate.sigmoid(), []
        for q, k, v in zip(*(t.split(self.segment, dim=2) for t in looks)):
            ask, key = nn.functional.elu(q) + 1, nn.functional.elu(k) + 1
            old = ask @ memory / (ask @ total + 1e-6)
            near = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
            answers.append(gate * old + (1 - gate) * near)
            # Only now does this segment go into the memory.
            new = v - key @ memory / (key @ total + 1e-6) if self.delta else v
            memory = memory + key.transpose(-1, -2) @ new
            total = total + key.sum(dim=2).unsqueeze(-1)
        return self.out(torch.cat(answers, dim=2).transpose(1, 2).reshape(batch, steps, width))`,
  test_time: `
class TestTimeLinear(nn.Module):
    """The memory is a small linear model that takes a training step on everything it reads (TTT-Linear)."""

    def __init__(self, width, heads, batch):
        super().__init__()
        size = width // heads
        self.heads, self.batch = heads, batch
        self.norm, self.after = nn.RMSNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.look, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.pace = nn.Linear(width, heads)  # a learning rate for every step
        self.share = nn.Parameter(1 / torch.arange(1.0, batch + 1))
        self.weight, self.bias = nn.Parameter(torch.randn(heads, size, size) * 0.02), nn.Parameter(torch.zeros(heads, 1, size))
        self.scale, self.shift = nn.Parameter(torch.ones(heads, 1, size)), nn.Parameter(torch.zeros(heads, 1, size))

    def level(self, x):
        spread = (x.var(dim=-1, keepdim=True, correction=0) + 1e-6).sqrt()
        return (x - x.mean(dim=-1, keepdim=True)) / spread, spread

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        pace = self.pace(x).sigmoid().transpose(1, 2).unsqueeze(2) * self.heads / width
        looks = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.look(x).chunk(3, dim=-1))
        weight, bias, answers = self.weight, self.bias, []
        for q, k, v, rate in zip(*(t.split(self.batch, dim=2) for t in looks), pace.split(self.batch, dim=3)):
            q, k = rotate(q), rotate(k)
            # The exercise: guess v - k from k. The slope of the error says how to change the model.
            guess, spread = self.level(k @ weight + bias)
            wrong = (guess * self.scale + self.shift - (v - k)) * self.scale
            slope = (wrong - wrong.mean(dim=-1, keepdim=True) - guess * (wrong * guess).mean(dim=-1, keepdim=True)) / spread
            # Each step answers with a model that has learned from the steps up to it.
            rate = (self.share[: q.shape[2], None].relu() * rate).tril()
            answer = q @ weight + bias - (rate * (q @ k.transpose(-1, -2) + 1)) @ slope
            answers.append(q + self.level(answer)[0] * self.scale + self.shift)
            change = rate[:, :, -1:].transpose(-1, -2) * slope
            weight, bias = weight - k.transpose(-1, -2) @ change, bias - change.sum(dim=2, keepdim=True)
        return self.out(self.after(torch.cat(answers, dim=2).transpose(1, 2).reshape(batch, steps, width)))`,
  memory_hops: `
class MemoryHops(nn.Module):
    """Read the last few steps several times with the same weights, as in end-to-end memory networks."""

    def __init__(self, width, size, hops, slots):
        super().__init__()
        self.hops, self.slots = hops, slots
        self.key, self.fact = nn.Linear(width, size, bias=False), nn.Linear(width, size, bias=False)
        self.key_age, self.fact_age = nn.Parameter(torch.randn(slots, size) * 0.05), nn.Parameter(torch.randn(slots, size) * 0.05)
        self.carry = nn.Linear(size, size, bias=False)

    def forward(self, x):
        key, fact = self.key(x), self.fact(x)
        now = torch.arange(x.shape[1], device=x.device)
        age = now[:, None] - now
        hidden, age = (age < 0) | (age >= self.slots), age.clamp(0, self.slots - 1).expand(len(x), -1, -1)
        state = torch.full_like(fact, 0.1)  # there is no question, so the first look is always the same
        for _ in range(self.hops):
            fit = state @ key.transpose(1, 2) + (state @ self.key_age.T).gather(2, age)
            trust = fit.masked_fill(hidden, float("-inf")).softmax(dim=-1)
            trust_age = trust.new_zeros(*trust.shape[:2], self.slots).scatter_add(2, age, trust)
            found = trust @ fact + trust_age @ self.fact_age
            bent, straight = (self.carry(state) + found).tensor_split(2, dim=-1)
            state = torch.cat([bent.relu(), straight], dim=-1)
        return state`,
};

export const LONGTERM_KERAS: Record<string, string> = {
  transformer_xl: `
@keras.saving.register_keras_serializable()
class SegmentAttention(layers.Layer):
    """Attention over this segment and the last one, by distance instead of position."""

    def __init__(self, heads, segment, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.segment = heads, segment

    def build(self, shape):
        width = shape[-1] // 3
        self.distance = self.add_weight(shape=(width, width), initializer="glorot_uniform")
        start = keras.initializers.RandomNormal(stddev=0.02)
        self.lean = self.add_weight(shape=(2, self.heads, 1, width // self.heads), initializer=start)  # u and v in the paper

    def call(self, looks):
        steps, width = looks.shape[1], looks.shape[2] // 3
        size = width // self.heads
        looks = ops.reshape(looks, (-1, steps, 3, self.heads, size))
        q, k, v = (ops.transpose(looks[:, :, i], (0, 2, 1, 3)) for i in range(3))
        now = np.arange(steps)
        wave = now[:, None] * 10000.0 ** (-np.arange(0, width, 2) / width)
        wave = np.concatenate([np.sin(wave), np.cos(wave)], axis=-1).astype("float32")
        far = ops.reshape(ops.matmul(wave, self.distance), (steps, self.heads, size))
        age = now[:, None] - now
        # Does the word fit, and does the distance fit?
        fit = ops.matmul(q + self.lean[0], ops.transpose(k, (0, 1, 3, 2)))
        fit = fit + ops.einsum("bhis,ijhs->bhij", q + self.lean[1], ops.take(far, np.maximum(age, 0), axis=0))
        part = now // self.segment
        hidden = ((age < 0) | (part[:, None] - part > 1)).astype("float32")
        found = ops.matmul(ops.softmax(fit * size**-0.5 - 1e9 * hidden, axis=-1), v)
        return ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width))


def transformer_xl_block(width, heads, inner, segment):
    """Attention with one segment of memory, then a dense part, as in Transformer-XL."""

    def apply(x):
        found = SegmentAttention(heads, segment)(layers.Dense(3 * width, use_bias=False)(x))
        x = layers.LayerNormalization(epsilon=1e-5)(x + layers.Dense(width, use_bias=False)(found))
        return layers.LayerNormalization(epsilon=1e-5)(x + layers.Dense(width)(layers.Dense(inner, activation="relu")(x)))

    return apply`,
  infini: `
@keras.saving.register_keras_serializable()
class SegmentMemory(layers.Layer):
    """Exact attention within a segment, blended with a fixed-size memory of all segments before."""

    def __init__(self, heads, segment, delta, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.segment, self.delta = heads, segment, delta

    def build(self, shape):
        self.gate = self.add_weight(shape=(self.heads, 1, 1), initializer="zeros")

    def call(self, looks):
        steps, width = looks.shape[1], looks.shape[2] // 3
        size = width // self.heads
        looks = ops.transpose(ops.reshape(looks, (-1, steps, 3, self.heads, size)), (2, 0, 3, 1, 4))
        gate, answers = ops.sigmoid(self.gate), []
        memory = total = None
        for start in range(0, steps, self.segment):
            q, k, v = (looks[i][:, :, start : start + self.segment] for i in range(3))
            ask, key = ops.elu(q) + 1, ops.elu(k) + 1
            flipped = ops.transpose(key, (0, 1, 3, 2))
            old = 0.0 if memory is None else ops.matmul(ask, memory) / (ops.matmul(ask, total) + 1e-6)
            later = np.triu(np.ones((q.shape[2], q.shape[2]), "float32"), 1)
            fit = ops.matmul(rotate(q), ops.transpose(rotate(k), (0, 1, 3, 2))) * size**-0.5
            near = ops.matmul(ops.softmax(fit - 1e9 * later, axis=-1), v)
            answers.append(gate * old + (1 - gate) * near)
            # Only now does this segment go into the memory.
            if self.delta and memory is not None:
                v = v - ops.matmul(key, memory) / (ops.matmul(key, total) + 1e-6)
            fresh, count = ops.matmul(flipped, v), ops.sum(flipped, axis=-1, keepdims=True)
            memory, total = (fresh, count) if memory is None else (memory + fresh, total + count)
        return ops.reshape(ops.transpose(ops.concatenate(answers, axis=2), (0, 2, 1, 3)), (-1, steps, width))


def infini_attention(width, heads, segment, delta):
    def apply(x):
        looks = layers.Dense(3 * width, use_bias=False)(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Dense(width, use_bias=False)(SegmentMemory(heads, segment, delta)(looks))

    return apply`,
  test_time: `
@keras.saving.register_keras_serializable()
class LearningMemory(layers.Layer):
    """A small linear model that takes a training step on everything it reads (TTT-Linear)."""

    def __init__(self, heads, batch, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.batch = heads, batch

    def build(self, looks_shape, pace_shape):
        size = looks_shape[-1] // 3 // self.heads
        self.share = self.add_weight(shape=(self.batch, 1), initializer="ones")
        self.share.assign(1 / np.arange(1, self.batch + 1, dtype="float32")[:, None])
        self.weight = self.add_weight(shape=(self.heads, size, size), initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.bias = self.add_weight(shape=(self.heads, 1, size), initializer="zeros")
        self.scale = self.add_weight(shape=(self.heads, 1, size), initializer="ones")
        self.shift = self.add_weight(shape=(self.heads, 1, size), initializer="zeros")

    def level(self, x):
        spread = ops.sqrt(ops.var(x, axis=-1, keepdims=True) + 1e-6)
        return (x - ops.mean(x, axis=-1, keepdims=True)) / spread, spread

    def call(self, looks, pace):
        steps, width = looks.shape[1], looks.shape[2] // 3
        size = width // self.heads
        looks = ops.transpose(ops.reshape(looks, (-1, steps, 3, self.heads, size)), (2, 0, 3, 1, 4))
        pace = ops.transpose(pace, (0, 2, 1))[:, :, None] / size
        weight, bias, answers = self.weight, self.bias, []
        for start in range(0, steps, self.batch):
            q, k, v = (looks[i][:, :, start : start + self.batch] for i in range(3))
            q, k = rotate(q), rotate(k)
            count, flipped = q.shape[2], ops.transpose(k, (0, 1, 3, 2))
            # The exercise: guess v - k from k. The slope of the error says how to change the model.
            guess, spread = self.level(ops.matmul(k, weight) + bias)
            wrong = (guess * self.scale + self.shift - (v - k)) * self.scale
            slope = wrong - ops.mean(wrong, axis=-1, keepdims=True) - guess * ops.mean(wrong * guess, axis=-1, keepdims=True)
            slope = slope / spread
            # Each step answers with a model that has learned from the steps up to it.
            past = np.tril(np.ones((count, count), "float32"))
            rate = ops.relu(self.share[:count]) * pace[:, :, :, start : start + count] * past
            answer = ops.matmul(q, weight) + bias - ops.matmul(rate * (ops.matmul(q, flipped) + 1), slope)
            answers.append(q + self.level(answer)[0] * self.scale + self.shift)
            change = ops.transpose(rate[:, :, count - 1 :], (0, 1, 3, 2)) * slope
            weight, bias = weight - ops.matmul(flipped, change), bias - ops.sum(change, axis=2, keepdims=True)
        return ops.reshape(ops.transpose(ops.concatenate(answers, axis=2), (0, 2, 1, 3)), (-1, steps, width))


def test_time_linear(width, heads, batch):
    def apply(x):
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        pace = layers.Dense(heads, activation="sigmoid")(x)  # a learning rate for every step
        found = LearningMemory(heads, batch)(layers.Dense(3 * width, use_bias=False)(x), pace)
        return layers.Dense(width, use_bias=False)(layers.LayerNormalization(epsilon=1e-6)(found))

    return apply`,
  memory_hops: `
@keras.saving.register_keras_serializable()
class RepeatedReading(layers.Layer):
    """Read the last few steps several times with the same weights."""

    def __init__(self, hops, slots, **kwargs):
        super().__init__(**kwargs)
        self.hops, self.slots = hops, slots

    def build(self, key_shape, fact_shape):
        size, random = key_shape[-1], keras.initializers.RandomNormal
        self.key_age = self.add_weight(shape=(self.slots, size), initializer=random(stddev=0.05))
        self.fact_age = self.add_weight(shape=(self.slots, size), initializer=random(stddev=0.05))
        self.carry = self.add_weight(shape=(size, size), initializer="glorot_uniform")

    def call(self, key, fact):
        steps, half = key.shape[1], (key.shape[2] + 1) // 2
        age = np.arange(steps)[:, None] - np.arange(steps)
        hidden, age = ((age < 0) | (age >= self.slots)).astype("float32"), np.clip(age, 0, self.slots - 1)
        key_age, fact_age = ops.take(self.key_age, age, axis=0), ops.take(self.fact_age, age, axis=0)
        state = ops.full_like(fact, 0.1)  # there is no question, so the first look is always the same
        for _ in range(self.hops):
            fit = ops.matmul(state, ops.transpose(key, (0, 2, 1))) + ops.einsum("bis,ijs->bij", state, key_age)
            trust = ops.softmax(fit - 1e9 * hidden, axis=-1)
            found = ops.matmul(trust, fact) + ops.einsum("bij,ijs->bis", trust, fact_age)
            state = ops.matmul(state, self.carry) + found
            state = ops.concatenate([ops.relu(state[..., :half]), state[..., half:]], axis=-1)
        return state


def memory_hops(size, hops, slots):
    """Several readings of the last few steps, as in end-to-end memory networks."""

    def apply(x):
        key, fact = (layers.Dense(size, use_bias=False)(x) for _ in range(2))
        return RepeatedReading(hops, slots)(key, fact)

    return apply`,
};
