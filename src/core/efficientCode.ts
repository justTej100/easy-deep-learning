/** Python for the blocks in efficient.ts. */
export const EFFICIENT_TORCH: Record<string, string> = {
  mixture_of_blocks: `
class MixtureOfBlocks(nn.Module):
    """Rotary attention where each step reads only the few blocks that match it best, and its own (MoBA)."""

    def __init__(self, width, heads, groups, block, pick):
        super().__init__()
        self.heads, self.groups, self.size, self.block, self.pick = heads, groups, width // heads, block, pick
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width, bias=False)
        self.history = nn.Linear(width, 2 * groups * self.size, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        now = torch.arange(steps, device=x.device)
        turn = angles(now, self.size)
        q = self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2)
        k, v = (t.view(batch, steps, self.groups, -1).transpose(1, 2) for t in self.history(x).chunk(2, dim=-1))
        q, k = spin(q, turn), spin(k, turn)
        k, v = (t.repeat_interleave(self.heads // self.groups, dim=1) for t in (k, v))

        # Compare each question with the average key of every block. The own block always wins.
        own = now // self.block
        block = torch.arange((steps - 1) // self.block + 1, device=x.device)
        member = (own == block[:, None]).to(x.dtype) / self.block
        worth = q @ (member @ k).transpose(-1, -2)
        worth = worth.masked_fill(block > own[:, None], -1e9).masked_fill(block == own[:, None], 1e9)
        best = worth.topk(min(self.pick, len(block)), dim=-1).indices
        chosen = torch.zeros_like(worth, dtype=torch.bool).scatter(-1, best, True)[..., own]

        seen = chosen & (now <= now[:, None])
        found = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=seen)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  tensor_product: `
class TensorProductAttention(nn.Module):
    """Rotary attention whose questions, keys and values are sums of small products (TPA)."""

    def __init__(self, width, heads, ask, keep):
        super().__init__()
        self.heads, self.size, self.pieces = heads, width // heads, (ask, keep, keep)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.across = nn.ModuleList(nn.Linear(width, count * heads, bias=False) for count in self.pieces)
        self.along = nn.ModuleList(nn.Linear(width, count * self.size, bias=False) for count in self.pieces)
        self.out = nn.Linear(width, width, bias=False)
        for layer in (*self.across, *self.along):
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        turn = angles(torch.arange(steps, device=x.device), self.size)
        parts = []
        for i, count in enumerate(self.pieces):
            across = self.across[i](x).view(batch, steps, count, self.heads)
            along = self.along[i](x).view(batch, steps, count, self.size).transpose(1, 2)
            if i < 2:  # questions and keys know their place
                along = spin(along, turn)
            parts.append(torch.einsum("btch,bcts->bhts", across, along) / count)
        found = nn.functional.scaled_dot_product_attention(*parts, is_causal=True)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  forgetting: `
class ForgettingAttention(nn.Module):
    """Attention with a forget gate for every head instead of positions (FoX); pro adds blending, norms and an output gate."""

    def __init__(self, width, heads, pro=True):
        super().__init__()
        self.heads, self.pro = heads, pro
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.look = nn.Linear(width, 3 * width, bias=False)
        self.forget = nn.Linear(width, heads)
        nn.init.zeros_(self.forget.bias)
        self.out = nn.Linear(width, width, bias=False)
        if pro:
            self.blend = nn.Linear(width, 2 * heads, bias=False)
            self.gate = nn.Linear(width, width, bias=False)
            self.level = nn.ModuleList(nn.RMSNorm(width // heads, eps=1e-6) for _ in range(3))

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.look(x).chunk(3, dim=-1))
        if self.pro:  # blend each key and value with the one before
            blends = self.blend(x).sigmoid().transpose(1, 2).unsqueeze(-1).chunk(2, dim=1)
            k, v = (now * t + (1 - now) * nn.functional.pad(t, (0, 0, 1, -1)) for t, now in zip((k, v), blends))
            q, k = self.level[0](q), self.level[1](k)

        # How much is left of an old step: the product of all gates since then, added up as logarithms.
        kept = nn.functional.logsigmoid(self.forget(x)).cumsum(dim=1).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 + kept.unsqueeze(-1) - kept.unsqueeze(-2)
        later = torch.ones(steps, steps, dtype=torch.bool, device=x.device).triu(1)
        found = scores.masked_fill(later, -1e9).softmax(dim=-1) @ v
        if self.pro:
            found = self.level[2](found)
        found = found.transpose(1, 2).reshape(batch, steps, width)
        return self.out(found * self.gate(x).sigmoid() if self.pro else found)`,
  power_retention: `
class PowerRetention(nn.Module):
    """Attention with squared matches and a fading past, so its memory has a fixed size (Brumby).

    Worked out for all steps at once, like attention.
    """

    def __init__(self, width, heads, groups):
        super().__init__()
        self.heads, self.groups, self.size = heads, groups, width // heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width, bias=False)
        self.history = nn.Linear(width, 2 * groups * self.size, bias=False)
        self.fade = nn.Linear(width, groups, bias=False)
        self.level = nn.ModuleList(nn.RMSNorm(self.size, eps=1e-6) for _ in range(2))
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        turn = angles(torch.arange(steps, device=x.device), self.size)
        q = self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2)
        k, v = (t.view(batch, steps, self.groups, -1).transpose(1, 2) for t in self.history(x).chunk(2, dim=-1))
        q, k = spin(self.level[0](q), turn), spin(self.level[1](k), turn)
        kept = nn.functional.logsigmoid(self.fade(x)).cumsum(dim=1).transpose(1, 2)
        k, v, kept = (t.repeat_interleave(self.heads // self.groups, dim=1) for t in (k, v, kept))

        left = (kept.unsqueeze(-1) - kept.unsqueeze(-2)).clamp(max=0).exp()  # what is left of each older step
        share = ((q @ k.transpose(-1, -2) / self.size**0.5) ** 2 * left).tril()
        found = share @ v / (share.sum(dim=-1, keepdim=True) + 1e-6)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
};

export const EFFICIENT_KERAS: Record<string, string> = {
  mixture_of_blocks: `
def mixture_of_blocks(width, heads, groups, block, pick):
    """Rotary attention where each step reads only the few blocks that match it best, and its own (MoBA)."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        now = np.arange(steps)
        turn = angles(now, size)

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q = split(layers.Dense(width, use_bias=False)(x), heads)
        k, v = (split(t, groups) for t in ops.split(layers.Dense(2 * groups * size, use_bias=False)(x), 2, axis=-1))
        q, k = spin(q, turn), spin(k, turn)
        k, v = (ops.repeat(t, heads // groups, axis=1) for t in (k, v))

        # Compare each question with the average key of every block. The own block always wins.
        own, count = now // block, (steps - 1) // block + 1
        member = np.eye(count, dtype="float32")[own] / block
        average = ops.matmul(ops.transpose(k, (0, 1, 3, 2)), member)
        rule = 1e9 * (np.arange(count) == own[:, None]) - 1e9 * (np.arange(count) > own[:, None])
        worth = ops.stop_gradient(ops.matmul(q, average)) + rule.astype("float32")
        best = ops.top_k(worth, min(pick, count))[1]
        chosen = ops.take(ops.max(ops.one_hot(best, count), axis=-2), own, axis=-1)

        seen = chosen * np.tril(np.ones((steps, steps), dtype="float32"))
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - 1e9 * (1 - seen)
        found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
        return layers.Dense(width, use_bias=False)(ops.reshape(found, (-1, steps, width)))

    return apply`,
  tensor_product: `
def tensor_product_attention(width, heads, ask, keep):
    """Rotary attention whose questions, keys and values are sums of small products (TPA)."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        turn = angles(np.arange(steps), size)
        x = layers.RMSNormalization(epsilon=1e-6)(x)

        def build(count, turned):
            across = ops.reshape(layers.Dense(count * heads, use_bias=False)(x), (-1, steps, count, heads))
            along = ops.reshape(layers.Dense(count * size, use_bias=False)(x), (-1, steps, count, size))
            along = ops.transpose(along, (0, 2, 1, 3))
            if turned:  # questions and keys know their place
                along = spin(along, turn)
            return ops.einsum("btch,bcts->bhts", across, along) / count

        q, k, v = build(ask, True), build(keep, True), build(keep, False)
        hidden = (1e9 * np.triu(np.ones((steps, steps)), k=1)).astype("float32")
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - hidden
        found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
        return layers.Dense(width, use_bias=False)(ops.reshape(found, (-1, steps, width)))

    return apply`,
  forgetting: `
def forgetting_attention(width, heads, pro=True):
    """Attention with a forget gate for every head instead of positions (FoX); pro adds blending, norms and an output gate."""
    size = width // heads

    def level(x):
        return layers.RMSNormalization(epsilon=1e-6)(x)

    def apply(x):
        steps = x.shape[1]
        x = level(x)
        parts = ops.split(layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1)
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in parts)
        if pro:  # blend each key and value with the one before
            blends = ops.transpose(layers.Dense(2 * heads, activation="sigmoid", use_bias=False)(x), (0, 2, 1))
            blends = ops.split(ops.expand_dims(blends, -1), 2, axis=1)
            before = (ops.pad(t[:, :, :-1], ((0, 0), (0, 0), (1, 0), (0, 0))) for t in (k, v))
            k, v = (now * t + (1 - now) * old for t, now, old in zip((k, v), blends, before))
            q, k = level(q), level(k)

        # How much is left of an old step: the product of all gates since then, added up as logarithms.
        kept = ops.transpose(ops.cumsum(ops.log_sigmoid(layers.Dense(heads)(x)), axis=1), (0, 2, 1))
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5
        scores = scores + ops.expand_dims(kept, -1) - ops.expand_dims(kept, -2)
        hidden = (1e9 * np.triu(np.ones((steps, steps)), k=1)).astype("float32")
        found = ops.matmul(ops.softmax(scores - hidden), v)
        found = level(found) if pro else found
        found = ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width))
        if pro:
            found = found * layers.Dense(width, activation="sigmoid", use_bias=False)(x)
        return layers.Dense(width, use_bias=False)(found)

    return apply`,
  power_retention: `
def power_retention(width, heads, groups):
    """Attention with squared matches and a fading past, so its memory has a fixed size (Brumby).

    Worked out for all steps at once, like attention.
    """
    size = width // heads

    def level(x):
        return layers.RMSNormalization(epsilon=1e-6)(x)

    def apply(x):
        steps = x.shape[1]
        turn = angles(np.arange(steps), size)

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = level(x)
        q = split(layers.Dense(width, use_bias=False)(x), heads)
        k, v = (split(t, groups) for t in ops.split(layers.Dense(2 * groups * size, use_bias=False)(x), 2, axis=-1))
        q, k = spin(level(q), turn), spin(level(k), turn)
        kept = ops.transpose(ops.cumsum(ops.log_sigmoid(layers.Dense(groups, use_bias=False)(x)), axis=1), (0, 2, 1))
        k, v, kept = (ops.repeat(t, heads // groups, axis=1) for t in (k, v, kept))

        left = ops.exp(ops.minimum(ops.expand_dims(kept, -1) - ops.expand_dims(kept, -2), 0.0))  # what is left of each older step
        match = ops.square(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5)
        share = match * left * np.tril(np.ones((steps, steps), dtype="float32"))
        found = ops.matmul(share, v) / (ops.sum(share, axis=-1, keepdims=True) + 1e-6)
        return layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
};
