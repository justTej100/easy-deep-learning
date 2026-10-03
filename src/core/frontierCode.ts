/** Python for the blocks in frontier.ts. */

export const FRONTIER_TORCH: Record<string, string> = {
  rotary_latent: `
class AddLoss(torch.autograd.Function):
    """Passes x on unchanged and adds a second loss to the training."""

    @staticmethod
    def forward(ctx, x, loss):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, change):
        return change, change.new_ones(())


class RotaryLatentAttention(nn.Module):
    """Multi-head latent attention with rotary positions; with pick, only the steps a scout chooses are read (DSA)."""

    def __init__(self, width, heads, latent, size, turn, query, pick=0, scouts=0):
        super().__init__()
        self.heads, self.latent, self.size, self.turn, self.pick, self.scouts = heads, latent, size, turn, pick, scouts
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.squeeze = nn.Sequential(nn.Linear(width, query, bias=False), nn.RMSNorm(query, eps=1e-6))
        self.query = nn.Linear(query, heads * (size + turn), bias=False)
        self.store = nn.Linear(width, latent + turn, bias=False)  # all that has to be remembered per step
        self.level = nn.RMSNorm(latent, eps=1e-6)
        self.expand = nn.Linear(latent, 2 * heads * size, bias=False)
        self.out = nn.Linear(heads * size, width, bias=False)
        if pick:
            self.scout_query = nn.Linear(query, scouts * size, bias=False)
            self.scout_key = nn.Sequential(nn.Linear(width, size, bias=False), nn.LayerNorm(size))
            self.scout_weight = nn.Linear(width, scouts, bias=False)

    def scout(self, x, asked, turn, hidden):
        """A cheap score for every earlier step."""
        q = self.scout_query(asked).unflatten(-1, (self.scouts, self.size)).transpose(1, 2)
        k = self.scout_key(x).unsqueeze(1)
        q, k = (torch.cat([spin(t[..., : self.turn], turn), t[..., self.turn :]], dim=-1) for t in (q, k))
        weight = self.scout_weight(x).transpose(1, 2).unsqueeze(-1) * (self.scouts * self.size) ** -0.5
        return (weight * (q @ k.transpose(-1, -2)).relu()).sum(dim=1).masked_fill(hidden, -1e9)

    def forward(self, x):
        batch, steps, _ = x.shape
        x = self.norm(x)
        turn = angles(torch.arange(steps, device=x.device), self.turn)
        hidden = torch.ones(steps, steps, dtype=torch.bool, device=x.device).triu(1)

        asked = self.squeeze(x)
        q, q_place = self.query(asked).view(batch, steps, self.heads, -1).transpose(1, 2).split([self.size, self.turn], dim=-1)
        stored, k_place = self.store(x).split([self.latent, self.turn], dim=-1)
        k, v = self.expand(self.level(stored)).view(batch, steps, self.heads, -1).transpose(1, 2).chunk(2, dim=-1)
        place = spin(q_place, turn) @ spin(k_place, turn).unsqueeze(1).transpose(-1, -2)  # one key for all heads
        scores = (q @ k.transpose(-1, -2) + place) / (self.size + self.turn) ** 0.5
        scores = scores.masked_fill(hidden, -1e9)

        if self.pick:
            guess = self.scout(x.detach(), asked.detach(), turn, hidden)
            best = guess.topk(min(self.pick, steps), dim=-1).indices
            skipped = torch.ones_like(guess, dtype=torch.bool).scatter(-1, best, False)
            share = scores.masked_fill(skipped.unsqueeze(1), -1e9).softmax(dim=-1)
            # The scout learns from a loss of its own: guess where attention looks.
            real = share.mean(dim=1).detach()
            guess = guess.masked_fill(skipped, -1e9).log_softmax(dim=-1)
            share = AddLoss.apply(share, (real * ((real + 1e-9).log() - guess)).sum(dim=-1).mean())
        else:
            share = scores.softmax(dim=-1)
        return self.out((share @ v).transpose(1, 2).reshape(batch, steps, -1))`,
  native_sparse: `
class NativeSparseAttention(nn.Module):
    """Three looks back: at summaries of all blocks, at the few best blocks, and at the latest steps (NSA)."""

    def __init__(self, width, heads, groups, block, keep, recent):
        super().__init__()
        size, small = width // heads, max(1, width // 4)
        self.heads, self.groups, self.size, self.block, self.keep, self.recent = heads, groups, size, block, keep, recent
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width, bias=False)
        self.history = nn.Linear(width, 2 * groups * size, bias=False)
        self.place = nn.Parameter(torch.zeros(2, block, size))
        self.sums = nn.ModuleList(nn.Sequential(nn.Linear(block * size, size), nn.SiLU(), nn.Linear(size, size)) for _ in range(2))
        self.gate = nn.Sequential(nn.Linear(width, small), nn.SiLU(), nn.Linear(small, 3), nn.Sigmoid())
        self.out = nn.Linear(width, width, bias=False)

    def look(self, q, k, v, seen):
        k, v = (t.repeat_interleave(self.heads // self.groups, dim=1) for t in (k, v))
        share = (q @ k.transpose(-1, -2) / self.size**0.5).masked_fill(~seen, -1e9).softmax(dim=-1)
        share = share * seen.any(dim=-1, keepdim=True)  # nothing to see yet: add nothing
        return share @ v, share

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        q = self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2)
        k, v = (t.view(batch, steps, self.groups, -1).transpose(1, 2) for t in self.history(x).chunk(2, dim=-1))
        now = torch.arange(steps, device=x.device)
        turn = angles(now, self.size)

        # 1. A summary of every finished block. Blocks overlap by half.
        starts = torch.arange(0, steps - self.block + 1, self.block // 2, device=x.device)
        sums = [net((t.unfold(2, self.block, self.block // 2).transpose(-1, -2) + place).flatten(-2)) for net, t, place in zip(self.sums, (k, v), self.place)]
        q, k = spin(q, turn), spin(k, turn)
        summary, share = self.look(q, spin(sums[0], angles(starts, self.size)), sums[1], starts + self.block <= now[:, None] + 1)

        # 2. The blocks whose summaries got the most attention, plus the first one and the latest two.
        first = torch.arange(0, steps, self.block, device=x.device)
        overlap = (starts[:, None] < first + self.block) & (starts[:, None] + self.block > first)
        always = (first == 0) | (first > now[:, None] - 2 * self.block)
        worth = share.sum(dim=1).detach() @ overlap.to(x.dtype) + 1e3 * always
        best = worth.masked_fill(first > now[:, None], -1e9).topk(min(self.keep, len(first)), dim=-1).indices
        chosen = torch.zeros_like(worth, dtype=torch.bool).scatter(-1, best, True)[..., now // self.block]
        back = now[:, None] - now
        picked, _ = self.look(q, k, v, (chosen & (back >= 0)).unsqueeze(1))

        # 3. The latest steps.
        latest, _ = self.look(q, k, v, (back >= 0) & (back < self.recent))

        gates = self.gate(x).unsqueeze(1).unbind(dim=-1)
        found = sum(gate.unsqueeze(-1) * part for gate, part in zip(gates, (summary, picked, latest)))
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  deepnorm: `
class DeepNormTransformer(nn.Module):
    """Transformer layers that amplify the skip connection before each norm, as in GLM-130B."""

    def __init__(self, width, layers, heads, inner):
        super().__init__()
        self.heads, self.loud = heads, (2 * layers) ** 0.5
        self.layers = nn.ModuleList()
        for _ in range(layers):
            parts = dict(ask=nn.Linear(width, 2 * width), value=nn.Linear(width, width), out=nn.Linear(width, width), up=nn.Linear(width, 2 * inner), down=nn.Linear(inner, width))
            for name, part in parts.items():  # quieter weights the deeper the stack
                nn.init.xavier_normal_(part.weight, gain=1 if name == "ask" else 1 / self.loud)
                nn.init.zeros_(part.bias)
            self.layers.append(nn.ModuleDict({**parts, "norm1": nn.LayerNorm(width), "norm2": nn.LayerNorm(width)}))

    def attend(self, layer, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in (*layer["ask"](x).chunk(2, dim=-1), layer["value"](x)))
        found = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        return layer["out"](found.transpose(1, 2).reshape(batch, steps, width))

    def forward(self, x):
        for layer in self.layers:
            x = layer["norm1"](self.loud * x + self.attend(layer, x))
            a, b = layer["up"](x).chunk(2, dim=-1)
            x = layer["norm2"](self.loud * x + layer["down"](nn.functional.gelu(a) * b))
        return x`,
};

export const FRONTIER_KERAS: Record<string, string> = {
  rotary_latent: `
@keras.saving.register_keras_serializable()
class ReadPicked(layers.Layer):
    """Softmax over the steps the scout likes best. The scout learns from a loss of its own: guess where attention looks."""

    def __init__(self, pick, **kwargs):
        super().__init__(**kwargs)
        self.pick = pick

    def call(self, scores, guess):
        steps = guess.shape[-1]
        best = ops.top_k(guess, min(self.pick, steps))[1]
        skipped = 1 - ops.max(ops.one_hot(best, steps, dtype=guess.dtype), axis=-2)
        share = ops.softmax(scores - 1e9 * ops.expand_dims(skipped, 1))
        real = ops.stop_gradient(ops.mean(share, axis=1))
        guess = ops.log_softmax(guess - 1e9 * skipped)
        self.add_loss(ops.mean(ops.sum(real * (ops.log(real + 1e-9) - guess), axis=-1)))
        return share

    def get_config(self):
        return {**super().get_config(), "pick": self.pick}


def rotary_latent_attention(width, heads, latent, size, turn, query, pick=0, scouts=0):
    """Multi-head latent attention with rotary positions; with pick, only the steps a scout chooses are read (DSA)."""

    def dense(units):
        return layers.Dense(units, use_bias=False)

    def apply(x):
        steps = x.shape[1]
        angle = angles(np.arange(steps), turn)
        hidden = (1e9 * np.triu(np.ones((steps, steps)), k=1)).astype("float32")

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, t.shape[-1] // count)), (0, 2, 1, 3))

        def compare(a, b):
            return ops.matmul(a, ops.transpose(b, (0, 1, 3, 2)))

        def scout(x, asked):
            """A cheap score for every earlier step."""
            q = split(dense(scouts * size)(asked), scouts)
            k = split(layers.LayerNormalization(epsilon=1e-5)(dense(size)(x)), 1)
            q, k = (ops.concatenate([spin(t[..., :turn], angle), t[..., turn:]], axis=-1) for t in (q, k))
            weight = split(dense(scouts)(x), scouts) * (scouts * size) ** -0.5
            return ops.sum(weight * ops.relu(compare(q, k)), axis=1) - hidden

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        asked = layers.RMSNormalization(epsilon=1e-6)(dense(query)(x))
        q = split(dense(heads * (size + turn))(asked), heads)
        stored = dense(latent + turn)(x)  # all that has to be remembered per step
        kv = split(dense(2 * heads * size)(layers.RMSNormalization(epsilon=1e-6)(stored[..., :latent])), heads)
        place = compare(spin(q[..., size:], angle), spin(split(stored[..., latent:], 1), angle))  # one key for all heads
        scores = (compare(q[..., :size], kv[..., :size]) + place) / (size + turn) ** 0.5 - hidden
        share = ReadPicked(pick)(scores, scout(ops.stop_gradient(x), ops.stop_gradient(asked))) if pick else ops.softmax(scores)
        found = ops.transpose(ops.matmul(share, kv[..., size:]), (0, 2, 1, 3))
        return dense(width)(ops.reshape(found, (-1, steps, heads * size)))

    return apply`,
  native_sparse: `
@keras.saving.register_keras_serializable()
class BlockSummary(layers.Layer):
    """Sums up overlapping blocks of steps with a small network that knows the place inside each block."""

    def __init__(self, block, **kwargs):
        super().__init__(**kwargs)
        self.block = block

    def build(self, shape):
        size = shape[-1]
        self.place = self.add_weight(shape=(self.block, size), initializer="zeros")
        self.first, self.second = layers.Dense(size, activation="silu"), layers.Dense(size)
        self.first.build((None, self.block * size))
        self.second.build((None, size))

    def call(self, x):
        _, groups, steps, size = x.shape
        starts = np.arange(0, steps - self.block + 1, self.block // 2)
        blocks = ops.take(x, starts[:, None] + np.arange(self.block), axis=2) + self.place
        return self.second(self.first(ops.reshape(blocks, (-1, groups, len(starts), self.block * size))))

    def get_config(self):
        return {**super().get_config(), "block": self.block}


def native_sparse_attention(width, heads, groups, block, keep, recent):
    """Three looks back: at summaries of all blocks, at the few best blocks, and at the latest steps (NSA)."""
    size = width // heads

    def look(q, k, v, seen):
        k, v = (ops.repeat(t, heads // groups, axis=1) for t in (k, v))
        share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - 1e9 * (1 - seen))
        share = share * ops.max(seen, axis=-1, keepdims=True)  # nothing to see yet: add nothing
        return ops.matmul(share, v), share

    def apply(x):
        steps = x.shape[1]

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q = split(layers.Dense(width, use_bias=False)(x), heads)
        k, v = (split(t, groups) for t in ops.split(layers.Dense(2 * groups * size, use_bias=False)(x), 2, axis=-1))
        now = np.arange(steps)

        # 1. A summary of every finished block. Blocks overlap by half.
        starts = np.arange(0, steps - block + 1, block // 2)
        small_k, small_v = BlockSummary(block)(k), BlockSummary(block)(v)
        q, k = spin(q, angles(now, size)), spin(k, angles(now, size))
        done = (starts + block <= now[:, None] + 1).astype("float32")
        summary, share = look(q, spin(small_k, angles(starts, size)), small_v, done)

        # 2. The blocks whose summaries got the most attention, plus the first one and the latest two.
        first = np.arange(0, steps, block)
        overlap = ((starts[:, None] < first + block) & (starts[:, None] + block > first)).astype("float32")
        always = (first == 0) | (first > now[:, None] - 2 * block)
        bonus = (1e3 * always - 1e9 * (first > now[:, None])).astype("float32")
        worth = ops.matmul(ops.stop_gradient(ops.sum(share, axis=1)), overlap) + bonus
        best = ops.top_k(worth, min(keep, len(first)))[1]
        chosen = ops.take(ops.max(ops.one_hot(best, len(first)), axis=-2), now // block, axis=-1)
        back = now[:, None] - now
        picked, _ = look(q, k, v, ops.expand_dims(chosen * (back >= 0).astype("float32"), 1))

        # 3. The latest steps.
        latest, _ = look(q, k, v, ((back >= 0) & (back < recent)).astype("float32"))

        gates = layers.Dense(3, activation="sigmoid")(layers.Dense(max(1, width // 4), activation="silu")(x))
        found = sum(ops.expand_dims(gates[..., i : i + 1], 1) * part for i, part in enumerate((summary, picked, latest)))
        return layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
  deepnorm: `
def deepnorm_transformer(width, layers, heads, inner):
    """Transformer layers that amplify the skip connection before each norm, as in GLM-130B."""
    loud, size = (2 * layers) ** 0.5, width // heads

    def dense(units, quiet=True):  # quieter weights the deeper the stack
        start = keras.initializers.VarianceScaling(1 / loud**2 if quiet else 1.0, mode="fan_avg", distribution="untruncated_normal")
        return keras.layers.Dense(units, kernel_initializer=start)

    def norm(x):
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    def attend(x):
        steps = x.shape[1]
        parts = (*ops.split(dense(2 * width, quiet=False)(x), 2, axis=-1), dense(width)(x))
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in parts)
        scores = ops.matmul(rotate(q), ops.transpose(rotate(k), (0, 1, 3, 2))) / size**0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
        return dense(width)(ops.reshape(found, (-1, steps, width)))

    def apply(x):
        for _ in range(layers):
            x = norm(loud * x + attend(x))
            a, b = ops.split(dense(2 * inner)(x), 2, axis=-1)
            x = norm(loud * x + dense(width)(ops.gelu(a, approximate=False) * b))
        return x

    return apply`,
};
