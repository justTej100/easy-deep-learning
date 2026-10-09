/** Python for the blocks in robots.ts. */
export const ROBOTS_TORCH: Record<string, string> = {
  token_learner: `
class TokenLearner(nn.Module):
    """Boil a picture down to a few vectors. Each learns which places to average, as in RT-1."""

    def __init__(self, width, tokens, inner):
        super().__init__()
        self.pick = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, tokens))

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        share = self.pick(x).softmax(dim=1)  # over all places
        return share.transpose(1, 2) @ x`,
  film_conv1d: `
class FilmConv1d(nn.Module):
    """Two filters along a sequence. A guide scales and shifts the channels in between, as in Diffusion Policy."""

    def __init__(self, inputs, outputs, guide, kernel):
        super().__init__()

        def filters(size):
            return nn.Sequential(nn.Conv1d(size, outputs, kernel, padding=kernel // 2), nn.GroupNorm(8, outputs), nn.Mish())

        self.first, self.second = filters(inputs), filters(outputs)
        self.steer = nn.Sequential(nn.Mish(), nn.Linear(guide, 2 * outputs))
        self.skip = nn.Conv1d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x, guide):
        x = x.transpose(1, 2)
        scale, shift = self.steer(guide).unsqueeze(-1).chunk(2, dim=1)
        y = self.second(scale * self.first(x) + shift)
        return (y + self.skip(x)).transpose(1, 2)`,
  action_queries: `
class ActionLayer(nn.Module):
    """The moves look at each other, then at what the robot sees."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.talk = nn.MultiheadAttention(width, heads, batch_first=True)
        self.look = nn.MultiheadAttention(width, heads, batch_first=True)
        self.think = nn.Sequential(nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width))
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))

    def forward(self, plan, place, seen):
        ask = plan + place
        plan = self.norm1(plan + self.talk(ask, ask, plan, need_weights=False)[0])
        plan = self.norm2(plan + self.look(plan + place, seen, seen, need_weights=False)[0])
        return self.norm3(plan + self.think(plan))


class ActionQueries(nn.Module):
    """Plan many moves at once: one learned question per move, as in ACT."""

    def __init__(self, width, steps, layers, heads, inner):
        super().__init__()
        self.place = nn.Parameter(torch.randn(1, steps, width))
        self.blocks = nn.ModuleList(ActionLayer(width, heads, inner) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def forward(self, seen):
        place = self.place.expand(seen.shape[0], -1, -1)
        plan = torch.zeros_like(place)
        for block in self.blocks:
            plan = block(plan, place, seen)
        return self.norm(plan)`,
};

export const ROBOTS_KERAS: Record<string, string> = {
  token_learner: `
def token_learner(tokens, inner):
    """Boil a picture down to a few vectors. Each learns which places to average, as in RT-1."""

    def apply(x):
        x = ops.reshape(x, (-1, x.shape[1] * x.shape[2], x.shape[3]))
        score = keras.layers.Dense(inner)(keras.layers.LayerNormalization(epsilon=1e-6)(x))
        score = keras.layers.Dense(tokens)(ops.gelu(score, approximate=False))
        share = ops.softmax(score, axis=1)  # over all places
        return ops.matmul(ops.transpose(share, (0, 2, 1)), x)

    return apply`,
  film_conv1d: `
def film_conv1d(outputs, kernel):
    """Two filters along a sequence. A guide scales and shifts the channels in between, as in Diffusion Policy."""

    def mish(x):
        return x * ops.tanh(ops.softplus(x))

    def filters(x):
        x = keras.layers.Conv1D(outputs, kernel, padding="same")(x)
        return mish(keras.layers.GroupNormalization(8, epsilon=1e-5)(x))

    def apply(x, guide):
        steer = ops.reshape(keras.layers.Dense(2 * outputs)(mish(guide)), (-1, 1, 2 * outputs))
        scale, shift = ops.split(steer, 2, axis=-1)
        y = filters(scale * filters(x) + shift)
        return y + (x if x.shape[-1] == outputs else keras.layers.Conv1D(outputs, 1)(x))

    return apply`,
  action_queries: `
def action_queries(steps, depth, heads, inner):
    """Plan many moves at once: one learned question per move, as in ACT."""

    def apply(seen):
        width = seen.shape[-1]

        def level(x):
            return keras.layers.LayerNormalization(epsilon=1e-5)(x)

        def look(ask, keys, values):
            return keras.layers.MultiHeadAttention(heads, width // heads)(ask, values, key=keys)

        place = LearnedStart(steps, width)(seen)
        plan = ops.zeros_like(place)
        for _ in range(depth):
            ask = plan + place
            plan = level(plan + look(ask, ask, plan))  # the moves look at each other
            plan = level(plan + look(plan + place, seen, seen))  # then at what the robot sees
            plan = level(plan + keras.layers.Dense(width)(keras.layers.Dense(inner, activation="relu")(plan)))
        return level(plan)

    return apply`,
};
