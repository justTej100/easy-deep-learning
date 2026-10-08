/** Python for the blocks in chatlms.ts. */
export const CHATLMS_TORCH: Record<string, string> = {
  palm_block: `
class PalmBlock(nn.Module):
    """Attention and a gated dense part side by side, from one shared norm, as in PaLM."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, bias=False)
        self.query, self.history = nn.Linear(width, width, bias=False), nn.Linear(width, 2 * width // heads, bias=False)
        self.found = nn.Linear(width, width, bias=False)
        self.up, self.down = nn.Linear(width, 2 * inner, bias=False), nn.Linear(inner, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        q = self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2)
        k, v = self.history(x).unsqueeze(1).chunk(2, dim=-1)  # one key and value for all heads
        k, v = rotate(k).expand_as(q), v.expand_as(q)
        found = nn.functional.scaled_dot_product_attention(rotate(q), k, v, is_causal=True)
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.found(found.transpose(1, 2).reshape(batch, steps, width)) + self.down(nn.functional.silu(gate) * value)`,
  capped_attention: `
class CappedAttention(nn.Module):
    """Causal attention whose scores level off at a limit, with a norm before and after, as in Gemma 2."""

    def __init__(self, width, heads, groups, size, window, cap):
        super().__init__()
        self.heads, self.groups, self.window, self.cap = heads, groups, window, cap
        self.norm, self.after = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Linear(width, heads * size, bias=False)
        self.history = nn.Linear(width, 2 * groups * size, bias=False)
        self.out = nn.Linear(heads * size, width, bias=False)

    def forward(self, x):
        batch, steps, _ = x.shape
        x = self.norm(x)
        q = self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2)
        k, v = (t.view(batch, steps, self.groups, -1).transpose(1, 2) for t in self.history(x).chunk(2, dim=-1))
        k, v = (t.repeat_interleave(self.heads // self.groups, dim=1) for t in (rotate(k), v))
        scores = rotate(q) @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
        scores = self.cap * torch.tanh(scores / self.cap)  # never beyond the limit
        seen = torch.ones(steps, steps, dtype=torch.bool, device=x.device).tril()
        if self.window:
            seen = seen.triu(1 - self.window)
        found = scores.masked_fill(~seen, float("-inf")).softmax(dim=-1) @ v
        return self.after(self.out(found.transpose(1, 2).reshape(batch, steps, -1)))`,
  switch_experts: `
class SwitchExperts(nn.Module):
    """A router sends each step to one expert and scales the answer by its probability (Switch Transformer).

    At this size it is simplest to run every expert and zero the ones not picked.
    Large models skip them, which is where the speed comes from.
    """

    def __init__(self, width, experts, inner):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.randn(experts, width, inner) * width**-0.5)
        self.down = nn.Parameter(torch.randn(experts, inner, width) * inner**-0.5)

    def forward(self, x):
        x = self.norm(x)
        share = self.router(x).softmax(dim=-1)
        share = share * (share == share.amax(dim=-1, keepdim=True))  # only the best one stays
        inside = torch.relu(torch.einsum("btl,elf->btef", x, self.up))
        return torch.einsum("btef,efl,bte->btl", inside, self.down, share)`,
  depth_router: `
class DepthRouter(nn.Module):
    """Only the best-scored steps go through attention and a dense part (Mixture-of-Depths).

    A step is picked if it is among the best so far, so nothing depends on later steps.
    At this size it is simplest to run every step and zero the ones not picked.
    """

    def __init__(self, width, heads, inner, keep):
        super().__init__()
        self.heads, self.keep = heads, keep
        self.score = nn.Linear(width, 1, bias=False)
        self.norm, self.level = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(width, eps=1e-6)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.up, self.down = nn.Linear(width, 2 * inner, bias=False), nn.Linear(inner, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        score = self.score(x)
        better = (score.transpose(1, 2) > score).tril().sum(dim=-1, keepdim=True)  # earlier steps with a higher score
        picked = better * 100 < self.keep * torch.arange(1, steps + 1, device=x.device)[:, None]
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        seen = (picked.transpose(1, 2) & torch.ones(steps, steps, dtype=torch.bool, device=x.device).tril()).unsqueeze(1)
        found = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=seen)
        found = self.out(found.transpose(1, 2).reshape(batch, steps, width))
        gate, value = self.up(self.level(x + found)).chunk(2, dim=-1)
        return score * picked * (found + self.down(nn.functional.silu(gate) * value))  # the score learns by scaling the result`,
};

export const CHATLMS_KERAS: Record<string, string> = {
  palm_block: `
def palm_block(width, heads, inner):
    """Attention and a gated dense part side by side, from one shared norm, as in PaLM."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        x = layers.LayerNormalization(epsilon=1e-5, center=False)(x)
        q = ops.transpose(ops.reshape(layers.Dense(width, use_bias=False)(x), (-1, steps, heads, size)), (0, 2, 1, 3))
        k, v = ops.split(ops.expand_dims(layers.Dense(2 * size, use_bias=False)(x), 1), 2, axis=-1)  # one key and value for all heads
        scores = ops.matmul(rotate(q), ops.transpose(rotate(k), (0, 1, 3, 2))) / size**0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        found = ops.reshape(ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3)), (-1, steps, width))
        gate, value = ops.split(layers.Dense(2 * inner, use_bias=False)(x), 2, axis=-1)
        return layers.Dense(width, use_bias=False)(found) + layers.Dense(width, use_bias=False)(ops.silu(gate) * value)

    return apply`,
  capped_attention: `
def capped_attention(width, heads, groups, size, window, cap):
    """Causal attention whose scores level off at a limit, with a norm before and after, as in Gemma 2."""

    def apply(x):
        steps = x.shape[1]

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q = split(layers.Dense(heads * size, use_bias=False)(x), heads)
        k, v = (split(t, groups) for t in ops.split(layers.Dense(2 * groups * size, use_bias=False)(x), 2, axis=-1))
        k, v = ops.repeat(rotate(k), heads // groups, axis=1), ops.repeat(v, heads // groups, axis=1)
        scores = ops.matmul(rotate(q), ops.transpose(k, (0, 1, 3, 2))) / size**0.5
        scores = ops.tanh(scores / cap) * cap  # never beyond the limit
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        if window:  # and those too far back
            scores = scores - 1e9 * ops.tril(ops.ones((steps, steps)), k=-window)
        found = ops.reshape(ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3)), (-1, steps, heads * size))
        return layers.RMSNormalization(epsilon=1e-6)(layers.Dense(width, use_bias=False)(found))

    return apply`,
  switch_experts: `
def switch_experts(width, experts, inner):
    """A router sends each step to one expert and scales the answer by its probability (Switch Transformer).

    At this size it is simplest to run every expert and zero the ones not picked.
    Large models skip them, which is where the speed comes from.
    """

    def apply(x):
        steps = x.shape[1]
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        share = ops.softmax(layers.Dense(experts, use_bias=False)(x))
        share = ops.where(share < ops.max(share, axis=-1, keepdims=True), 0.0, share)  # only the best one stays
        inside = ops.relu(layers.EinsumDense("btl,elf->btef", output_shape=(steps, experts, inner))(x))
        results = layers.EinsumDense("btef,efl->btel", output_shape=(steps, experts, width))(inside)
        return ops.sum(results * ops.expand_dims(share, -1), axis=2)

    return apply`,
  depth_router: `
def depth_router(width, heads, inner, keep):
    """Only the best-scored steps go through attention and a dense part (Mixture-of-Depths).

    A step is picked if it is among the best so far, so nothing depends on later steps.
    At this size it is simplest to run every step and zero the ones not picked.
    """
    size = width // heads

    def apply(x):
        steps = x.shape[1]
        score = layers.Dense(1, use_bias=False)(x)
        higher = ops.cast(ops.transpose(score, (0, 2, 1)) > score, "float32")
        better = ops.sum(higher * np.tril(np.ones((steps, steps), "float32")), axis=-1, keepdims=True)  # earlier steps with a higher score
        picked = ops.cast(better * 100 < keep * np.arange(1, steps + 1, dtype="float32")[:, None], "float32")
        q, k, v = (
            ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3))
            for t in ops.split(layers.Dense(3 * width, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x)), 3, axis=-1)
        )
        seen = ops.expand_dims(ops.transpose(picked, (0, 2, 1)) * np.tril(np.ones((steps, steps), "float32")), 1)
        scores = ops.matmul(rotate(q), ops.transpose(rotate(k), (0, 1, 3, 2))) / size**0.5
        found = ops.matmul(ops.softmax(scores - 1e9 * (1 - seen)), v)
        found = layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))
        gate, value = ops.split(layers.Dense(2 * inner, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x + found)), 2, axis=-1)
        return score * picked * (found + layers.Dense(width, use_bias=False)(ops.silu(gate) * value))  # the score learns by scaling the result

    return apply`,
};
