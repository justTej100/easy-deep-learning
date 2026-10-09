/** Python for the blocks in together.ts. */
export const TOGETHER_TORCH: Record<string, string> = {
  probe_pool: `
class ProbePool(nn.Module):
    """One learned question sums up the whole sequence, as in SigLIP."""

    def __init__(self, width, heads):
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, 1, width) * width**-0.5)
        self.look, self.norm = nn.MultiheadAttention(width, heads, batch_first=True), nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        y, _ = self.look(self.probe.expand(len(x), -1, -1), x, x, need_weights=False)
        return (y + self.mlp(self.norm(y)))[:, 0]`,
  query_pool: `
class QueryPool(nn.Module):
    """Every learned query takes its own weighted average of the sequence, as in CoCa."""

    def __init__(self, width, queries, heads):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, queries, width))
        self.norm_q, self.norm_x = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.look = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        q, x = self.norm_q(self.queries).expand(len(x), -1, -1), self.norm_x(x)
        return self.look(q, x, x, need_weights=False)[0]`,
  query_former: `
class QueryLayer(nn.Module):
    """Queries talk to each other, some layers also look at the input, then a small dense network."""

    def __init__(self, width, heads, looks):
        super().__init__()
        self.talk, self.norm1 = nn.MultiheadAttention(width, heads, batch_first=True), nn.LayerNorm(width, eps=1e-6)
        self.looks = looks
        if looks:
            self.look, self.norm2 = nn.MultiheadAttention(width, heads, batch_first=True), nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.norm3 = nn.LayerNorm(width, eps=1e-6)

    def forward(self, q, x):
        q = self.norm1(q + self.talk(q, q, q, need_weights=False)[0])
        if self.looks:
            q = self.norm2(q + self.look(q, x, x, need_weights=False)[0])
        return self.norm3(q + self.mlp(q))


class QueryFormer(nn.Module):
    """A few learned queries collect what matters from the input, as in the Q-Former of BLIP-2."""

    def __init__(self, width, queries, layers, heads):
        super().__init__()
        self.queries, self.norm = nn.Parameter(torch.randn(1, queries, width) * 0.02), nn.LayerNorm(width, eps=1e-6)
        self.layers = nn.ModuleList([QueryLayer(width, heads, looks=i % 2 == 0) for i in range(layers)])

    def forward(self, x):
        q = self.norm(self.queries).expand(len(x), -1, -1)
        for layer in self.layers:
            q = layer(q, x)
        return q`,
  closest_match: `
class ClosestMatch(nn.Module):
    """Compare every piece with every letter and score by the closest pairs, as in BLIP-2 and FILIP."""

    def __init__(self, keep):
        super().__init__()
        self.keep = keep
        self.sharpness = nn.Parameter(torch.tensor(2.6593))  # learned: how much a small difference counts

    def forward(self, seen, captions):
        seen, captions = (t if t.dim() == 3 else t[:, None] for t in (seen, captions))  # one list is a single piece
        seen, captions = nn.functional.normalize(seen, dim=-1), nn.functional.normalize(captions, dim=-1)
        fit = torch.einsum("bpd,cld->bcpl", seen, captions).amax(dim=3)  # the best letter for each piece
        fit = fit.amax(dim=2) if self.keep == "best" else fit.mean(dim=2)
        return self.sharpness.exp().clamp(max=100) * fit`,
};

export const TOGETHER_KERAS: Record<string, string> = {
  learned_queries: `
@keras.saving.register_keras_serializable()
class LearnedQueries(layers.Layer):
    """A few learned vectors, the same for every example."""

    def __init__(self, count, spread, **kwargs):
        super().__init__(**kwargs)
        self.count, self.spread = count, spread

    def build(self, shape):
        self.queries = self.add_weight(shape=(self.count, shape[-1]), initializer=keras.initializers.RandomNormal(stddev=self.spread))

    def call(self, x):
        return self.queries + ops.zeros_like(x[:, :1])  # one copy per example

    def get_config(self):
        return {**super().get_config(), "count": self.count, "spread": self.spread}`,
  probe_pool: `
def probe_pool(width, heads):
    """One learned question sums up the whole sequence, as in SigLIP."""

    def apply(x):
        probe = LearnedQueries(1, width**-0.5)(x)
        x = layers.MultiHeadAttention(heads, key_dim=width // heads)(probe, x)
        y = layers.Dense(4 * width, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(x))
        return layers.Reshape((width,))(layers.Add()([x, layers.Dense(width)(y)]))

    return apply`,
  query_pool: `
def query_pool(width, queries, heads):
    """Every learned query takes its own weighted average of the sequence, as in CoCa."""

    def apply(x):
        q = layers.LayerNormalization(epsilon=1e-6)(LearnedQueries(queries, 1.0)(x))
        return layers.MultiHeadAttention(heads, key_dim=width // heads)(q, layers.LayerNormalization(epsilon=1e-6)(x))

    return apply`,
  query_former: `
def query_former(width, queries, depth, heads):
    """A few learned queries collect what matters from the input, as in the Q-Former of BLIP-2."""

    def add(q, change):
        return layers.LayerNormalization(epsilon=1e-6)(layers.Add()([q, change]))

    def apply(x):
        q = layers.LayerNormalization(epsilon=1e-6)(LearnedQueries(queries, 0.02)(x))
        for i in range(depth):
            q = add(q, layers.MultiHeadAttention(heads, key_dim=width // heads)(q, q))  # queries talk to each other
            if i % 2 == 0:
                q = add(q, layers.MultiHeadAttention(heads, key_dim=width // heads)(q, x))  # and look at the input
            q = add(q, layers.Dense(width)(layers.Dense(4 * width, activation="gelu")(q)))
        return q

    return apply`,
  closest_match: `
@keras.saving.register_keras_serializable()
class ClosestMatch(layers.Layer):
    """Compare every piece with every letter and score by the closest pairs, as in BLIP-2 and FILIP."""

    def __init__(self, keep, **kwargs):
        super().__init__(**kwargs)
        self.keep = keep

    def build(self, *shapes):
        self.sharpness = self.add_weight(shape=(), initializer=keras.initializers.Constant(2.6593))  # how much a small difference counts

    def call(self, seen, captions):
        seen, captions = (t if len(t.shape) == 3 else ops.expand_dims(t, 1) for t in (seen, captions))  # one list is a single piece
        seen, captions = ops.normalize(seen, axis=-1), ops.normalize(captions, axis=-1)
        fit = ops.max(ops.einsum("bpd,cld->bcpl", seen, captions), axis=3)  # the best letter for each piece
        fit = ops.max(fit, axis=2) if self.keep == "best" else ops.mean(fit, axis=2)
        return ops.minimum(ops.exp(self.sharpness), 100.0) * fit

    def get_config(self):
        return {**super().get_config(), "keep": self.keep}`,
};
