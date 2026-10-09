/** Python for the blocks in vlas.ts. */
export const VLAS_TORCH: Record<string, string> = {
  two_experts: `
def turn_from(x, start):
    """Rotary positions that begin at a later step."""
    return rotate(nn.functional.pad(x, (0, 0, start, 0)))[..., start:, :]


class ExpertSide(nn.Module):
    """What one expert owns in one layer: its norms, its attention weights and its gated dense part."""

    def __init__(self, width, shared, heads, inner=None):
        super().__init__()
        self.heads, self.speaks = heads, inner is not None
        self.level = nn.RMSNorm(width, eps=1e-6)
        self.history = nn.Linear(width, 2 * (shared // heads), bias=False)  # all heads share one key and value
        if self.speaks:
            self.query, self.out = nn.Linear(width, shared, bias=False), nn.Linear(shared, width, bias=False)
            self.level_dense = nn.RMSNorm(width, eps=1e-6)
            self.up, self.down = nn.Linear(width, 2 * inner, bias=False), nn.Linear(inner, width, bias=False)

    def remember(self, x, start):
        k, v = self.history(self.level(x))[:, None].chunk(2, dim=-1)
        return turn_from(k, start), v

    def answer(self, x, k, v, start):
        q = turn_from(self.query(self.level(x)).unflatten(-1, (self.heads, -1)).transpose(1, 2), start)
        k, v = (t.expand(-1, self.heads, -1, -1) for t in (k, v))
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        gate, value = self.up(self.level_dense(x)).chunk(2, dim=-1)
        return x + self.down(nn.functional.gelu(gate, approximate="tanh") * value)


class TwoExperts(nn.Module):
    """A big expert sees, a small one plans moves and looks at both, as in pi0."""

    def __init__(self, width, small, heads, inner, small_inner, moves, layers):
        super().__init__()
        self.start = nn.Parameter(torch.randn(1, moves, small) * 0.02)
        # nobody reads the last answer of the big expert, so its last layer only makes keys and values
        self.big = nn.ModuleList(ExpertSide(width, width, heads, inner if i < layers - 1 else None) for i in range(layers))
        self.small = nn.ModuleList(ExpertSide(small, width, heads, small_inner) for _ in range(layers))
        self.last = nn.RMSNorm(small, eps=1e-6)

    def forward(self, seen):
        tiles, plan = seen.shape[1], self.start.expand(seen.shape[0], -1, -1)
        for big, small in zip(self.big, self.small):
            k, v = big.remember(seen, 0)
            own_k, own_v = small.remember(plan, tiles)
            plan = small.answer(plan, torch.cat([k, own_k], dim=2), torch.cat([v, own_v], dim=2), tiles)
            if big.speaks:  # the big expert never looks at the plan
                seen = big.answer(seen, k, v, 0)
        return self.last(plan)`,
  look_then_plan: `
class LookPlanLayer(nn.Module):
    """The plan looks at a source, or at itself, then a dense part."""

    def __init__(self, width, source, heads, inner):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.q, self.k, self.v, self.out = nn.Linear(width, width), nn.Linear(source, width), nn.Linear(source, width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x, source=None):
        y = self.norm(x)
        source = y if source is None else source
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (self.q(y), self.k(source), self.v(source)))
        x = x + self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.dense(x)


class LookThenPlan(nn.Module):
    """Learned moves take turns looking at the picture and at each other, as in GR00T N1."""

    def __init__(self, inputs, width, moves, heads, inner, layers):
        super().__init__()
        self.start = nn.Parameter(torch.randn(1, moves, width) * 0.02)
        self.level, self.last = nn.LayerNorm(inputs), nn.LayerNorm(width)
        self.layers = nn.ModuleList(LookPlanLayer(width, width if i % 2 else inputs, heads, inner) for i in range(layers))

    def forward(self, seen):
        seen, plan = self.level(seen), self.start.expand(seen.shape[0], -1, -1)
        for i, layer in enumerate(self.layers):
            plan = layer(plan) if i % 2 else layer(plan, seen)
        return self.last(plan)`,
};

export const VLAS_KERAS: Record<string, string> = {
  two_experts: `
def turn_from(x, start):
    """Rotary positions that begin at a later step."""
    return rotate(ops.pad(x, ((0, 0), (0, 0), (start, 0), (0, 0))))[:, :, start:]


def two_experts(small, heads, inner, small_inner, moves, layers):
    """A big expert sees, a small one plans moves and looks at both, as in pi0."""

    def dense(size):
        return keras.layers.Dense(size, use_bias=False)

    def level(x):
        return keras.layers.RMSNormalization(epsilon=1e-6)(x)

    def remember(y, size, start):  # all heads share one key and value
        k, v = ops.split(ops.expand_dims(dense(2 * size)(y), 1), 2, axis=-1)
        return turn_from(k, start), v

    def answer(x, y, k, v, wide, start):
        size, steps, width = k.shape[-1], *x.shape[1:]
        q = ops.transpose(ops.reshape(dense(heads * size)(y), (-1, steps, heads, size)), (0, 2, 1, 3))
        share = ops.softmax(ops.matmul(turn_from(q, start), ops.transpose(k, (0, 1, 3, 2))) / size**0.5)
        found = ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, steps, heads * size))
        x = x + dense(width)(found)
        gate, value = ops.split(dense(2 * wide)(level(x)), 2, axis=-1)
        return x + dense(width)(ops.gelu(gate, approximate=True) * value)

    def apply(seen):
        tiles, size = seen.shape[1], seen.shape[2] // heads
        plan = LearnedStart(moves, small)(seen)
        for i in range(layers):
            y, own = level(seen), level(plan)
            k, v = remember(y, size, 0)
            own_k, own_v = remember(own, size, tiles)
            plan = answer(plan, own, ops.concatenate([k, own_k], axis=2), ops.concatenate([v, own_v], axis=2), small_inner, tiles)
            if i < layers - 1:  # nobody reads the last answer of the big expert, and it never looks at the plan
                seen = answer(seen, y, k, v, inner, 0)
        return level(plan)

    return apply`,
  look_then_plan: `
def look_then_plan(width, moves, heads, inner, layers):
    """Learned moves take turns looking at the picture and at each other, as in GR00T N1."""
    dense = keras.layers.Dense

    def level(x):
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    def apply(seen):
        plan = LearnedStart(moves, width)(seen)
        seen = level(seen)
        for i in range(layers):
            y = level(plan)
            source = y if i % 2 else seen
            plan = plan + dense(width)(attend(dense(width)(y), dense(width)(source), dense(width)(source), heads))
            y = dense(inner)(level(plan))
            plan = plan + dense(width)(ops.gelu(y, approximate=False))
        return level(plan)

    return apply`,
};
