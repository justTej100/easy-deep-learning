/** Python for the blocks in values.ts. */
export const VALUES_TORCH: Record<string, string> = {
  dueling: `
class DuelingHead(nn.Module):
    """Score every answer as an overall value plus its advantage over the average answer."""

    def __init__(self, inputs, units, answers):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(inputs, units), nn.ReLU(), nn.Linear(units, 1))
        self.advantage = nn.Sequential(nn.Linear(inputs, units), nn.ReLU(), nn.Linear(units, answers))

    def forward(self, x):
        advantage = self.advantage(x)
        return self.value(x) + advantage - advantage.mean(dim=1, keepdim=True)`,
  impala: `
class ImpalaStage(nn.Module):
    """Filter, halve the picture, then a few residual blocks without norms, as in IMPALA."""

    def __init__(self, inputs, outputs, blocks):
        super().__init__()
        filters = lambda channels: nn.Conv2d(channels, outputs, 3, padding=1)
        self.start = nn.Sequential(filters(inputs), nn.MaxPool2d(3, stride=2, padding=1))
        self.blocks = nn.ModuleList(nn.Sequential(nn.ReLU(), filters(outputs), nn.ReLU(), filters(outputs)) for _ in range(blocks))

    def forward(self, x):
        x = self.start(x)
        for block in self.blocks:
            x = x + block(x)
        return x`,
  slot_experts: `
class SoftSlotExperts(nn.Module):
    """Every expert works on its own blends of all the places, as in Soft MoE."""

    def __init__(self, width, experts, slots, inner):
        super().__init__()
        self.score = nn.Linear(width, experts * slots, bias=False)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width)) for _ in range(experts))

    def forward(self, x):
        places = x.flatten(2).transpose(1, 2) if x.dim() == 4 else x  # one row per spot of the picture
        scores = self.score(places)
        slots = scores.softmax(dim=1).transpose(1, 2) @ places  # blend the places into slots
        done = [expert(part) for expert, part in zip(self.experts, slots.chunk(len(self.experts), dim=1))]
        y = scores.softmax(dim=2) @ torch.cat(done, dim=1)  # blend the answers for every place
        return y.transpose(1, 2).reshape(x.shape) if x.dim() == 4 else y`,
  running_norm: `
class RunningNorm(nn.Module):
    """Bring every input to the same scale, using the average and spread of all data seen so far."""

    def __init__(self, inputs):
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("spread", torch.ones(inputs))
        self.register_buffer("count", torch.tensor(0.0001))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                share = len(x) / (self.count + len(x))  # what this batch adds to all data so far
                gap = x.mean(0) - self.mean
                self.spread.copy_((1 - share) * self.spread + share * x.var(0, unbiased=False) + share * (1 - share) * gap**2)
                self.mean.add_(share * gap)
                self.count.add_(len(x))
        return (x - self.mean) / torch.sqrt(self.spread + 1e-8)`,
  simba: `
class SimbaBlock(nn.Module):
    """Normalize, widen, ReLU, narrow, and add the result to the input, as in SimBa."""

    def __init__(self, width, expand):
        super().__init__()
        self.steps = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, expand * width), nn.ReLU(), nn.Linear(expand * width, width))

    def forward(self, x):
        return x + self.steps(x)`,
  unit_dense: `
class UnitDense(nn.Module):
    """A dense layer without bias. The weights of every neuron have length 1."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(nn.init.orthogonal_(torch.empty(outputs, inputs)))

    def forward(self, x):
        return x @ nn.functional.normalize(self.weight, dim=1).T`,
  sphere_start: `
class UnitSphereStart(nn.Module):
    """Turn the inputs into a vector of length 1, as at the start of SimBaV2."""

    def __init__(self, inputs, units, shift):
        super().__init__()
        self.shift = shift
        self.dense = UnitDense(inputs + 1, units)
        self.scale = nn.Parameter(torch.full((units,), (2 / units) ** 0.5))

    def forward(self, x):
        x = nn.functional.pad(x, (0, 1), value=self.shift)  # keeps a trace of how large the inputs were
        x = nn.functional.normalize(x, dim=-1)
        return nn.functional.normalize(self.dense(x) * self.scale, dim=-1)`,
  simba_two: `
class SimbaV2Block(nn.Module):
    """Turn a vector of length 1 part of the way toward a new direction, as in SimBaV2."""

    def __init__(self, width, expand, depth):
        super().__init__()
        inner = expand * width
        self.widen, self.narrow = UnitDense(width, inner), UnitDense(inner, width)
        self.scale = nn.Parameter(torch.full((inner,), (2 / inner) ** 0.5))
        self.step = nn.Parameter(torch.full((width,), width**-0.5))
        self.start = width**0.5 / (depth + 1)  # the first step goes 1 / (depth + 1) of the way

    def forward(self, x):
        goal = self.narrow(torch.relu(self.widen(x) * self.scale) + 1e-8)
        goal = nn.functional.normalize(goal, dim=-1)
        return nn.functional.normalize(x + self.step * self.start * (goal - x), dim=-1)`,
};

export const VALUES_KERAS: Record<string, string> = {
  dueling: `
def dueling_head(units, answers):
    """Score every answer as an overall value plus its advantage over the average answer."""

    def apply(x):
        value = layers.Dense(1)(layers.Dense(units, activation="relu")(x))
        advantage = layers.Dense(answers)(layers.Dense(units, activation="relu")(x))
        return value + advantage - ops.mean(advantage, axis=1, keepdims=True)

    return apply`,
  impala: `
def impala_stage(outputs, blocks):
    """Filter, halve the picture, then a few residual blocks without norms, as in IMPALA."""

    def apply(x):
        x = layers.Conv2D(outputs, 3, padding="same")(x)
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
        for _ in range(blocks):
            y = layers.Conv2D(outputs, 3, padding="same")(layers.Activation("relu")(x))
            x = x + layers.Conv2D(outputs, 3, padding="same")(layers.Activation("relu")(y))
        return x

    return apply`,
  slot_experts: `
def soft_slot_experts(experts, slots, inner):
    """Every expert works on its own blends of all the places, as in Soft MoE."""

    def apply(x):
        shape, width = x.shape[1:], x.shape[-1]
        places = ops.reshape(x, (-1, int(np.prod(shape[:-1])), width))  # one row per spot of the picture
        scores = layers.Dense(experts * slots, use_bias=False)(places)
        parts = ops.matmul(ops.transpose(ops.softmax(scores, axis=1), (0, 2, 1)), places)  # blend the places into slots
        done = [layers.Dense(width)(layers.Dense(inner, activation="relu")(parts[:, i * slots : (i + 1) * slots])) for i in range(experts)]
        y = ops.matmul(ops.softmax(scores, axis=2), ops.concatenate(done, axis=1))  # blend the answers for every place
        return ops.reshape(y, (-1, *shape))

    return apply`,
  running_norm: `
@keras.saving.register_keras_serializable()
class RunningNorm(layers.Layer):
    """Bring every input to the same scale, using the average and spread of all data seen so far."""

    def build(self, shape):
        self.mean = self.add_weight(shape=(shape[-1],), initializer="zeros", trainable=False)
        self.spread = self.add_weight(shape=(shape[-1],), initializer="ones", trainable=False)
        self.count = self.add_weight(shape=(), initializer=keras.initializers.Constant(0.0001), trainable=False)

    def call(self, x, training=None):
        mean, spread = ops.convert_to_tensor(self.mean), ops.convert_to_tensor(self.spread)
        if training:
            size = ops.cast(ops.shape(x)[0], x.dtype)
            share = size / (self.count + size)  # what this batch adds to all data so far
            gap = ops.mean(x, axis=0) - mean
            spread = (1 - share) * spread + share * ops.var(x, axis=0) + share * (1 - share) * ops.square(gap)
            mean = mean + share * gap
            self.spread.assign(ops.stop_gradient(spread))
            self.mean.assign(ops.stop_gradient(mean))
            self.count.assign(self.count + size)
        return (x - ops.stop_gradient(mean)) / ops.sqrt(ops.stop_gradient(spread) + 1e-8)`,
  simba: `
def simba_block(expand):
    """Normalize, widen, ReLU, narrow, and add the result to the input, as in SimBa."""

    def apply(x):
        width = x.shape[-1]
        y = layers.LayerNormalization(epsilon=1e-5)(x)
        return x + layers.Dense(width)(layers.Dense(expand * width, activation="relu")(y))

    return apply`,
  sphere_start: `
@keras.saving.register_keras_serializable()
class UnitSphereStart(layers.Layer):
    """Turn the inputs into a vector of length 1, as at the start of SimBaV2."""

    def __init__(self, units, shift, **kwargs):
        super().__init__(**kwargs)
        self.units, self.shift = units, shift

    def build(self, shape):
        self.kernel = self.add_weight(shape=(shape[-1] + 1, self.units), initializer="orthogonal")
        self.scale = self.add_weight(shape=(self.units,), initializer=keras.initializers.Constant((2 / self.units) ** 0.5))

    def call(self, x):
        x = ops.pad(x, ((0, 0), (0, 1)), constant_values=self.shift)  # keeps a trace of how large the inputs were
        x = ops.matmul(ops.normalize(x, axis=-1), ops.normalize(self.kernel, axis=0))
        return ops.normalize(x * self.scale, axis=-1)

    def get_config(self):
        return {**super().get_config(), "units": self.units, "shift": self.shift}`,
  simba_two: `
@keras.saving.register_keras_serializable()
class SimbaV2Block(layers.Layer):
    """Turn a vector of length 1 part of the way toward a new direction, as in SimBaV2."""

    def __init__(self, expand, depth, **kwargs):
        super().__init__(**kwargs)
        self.expand, self.depth = expand, depth

    def build(self, shape):
        width, inner = shape[-1], self.expand * shape[-1]
        self.widen = self.add_weight(shape=(width, inner), initializer="orthogonal")
        self.narrow = self.add_weight(shape=(inner, width), initializer="orthogonal")
        self.scale = self.add_weight(shape=(inner,), initializer=keras.initializers.Constant((2 / inner) ** 0.5))
        self.step = self.add_weight(shape=(width,), initializer=keras.initializers.Constant(width**-0.5))
        self.start = width**0.5 / (self.depth + 1)  # the first step goes 1 / (depth + 1) of the way

    def call(self, x):
        goal = ops.relu(ops.matmul(x, ops.normalize(self.widen, axis=0)) * self.scale) + 1e-8
        goal = ops.normalize(ops.matmul(goal, ops.normalize(self.narrow, axis=0)), axis=-1)
        return ops.normalize(x + self.step * self.start * (goal - x), axis=-1)

    def get_config(self):
        return {**super().get_config(), "expand": self.expand, "depth": self.depth}`,
};
