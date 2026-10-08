/** Python for the blocks in newlms.ts. */
export const NEWLMS_TORCH: Record<string, string> = {
  chunked_attention: `
class ChunkedAttention(nn.Module):
    """Causal attention with rotary positions that never looks past the start of its own piece of text (Llama 4)."""

    def __init__(self, width, heads, groups, chunk, level):
        super().__init__()
        self.heads, self.groups, self.chunk, self.level = heads, groups, chunk, level
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width, bias=False)
        self.history = nn.Linear(width, 2 * groups * (width // heads), bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        q = rotate(self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2))
        k, v = (t.view(batch, steps, self.groups, -1).transpose(1, 2) for t in self.history(x).chunk(2, dim=-1))
        k = rotate(k)
        if self.level:  # the same size for all, without any weights
            q, k = (t * (t.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() for t in (q, k))
        k, v = (t.repeat_interleave(self.heads // self.groups, dim=1) for t in (k, v))
        piece = torch.arange(steps, device=x.device) // self.chunk
        seen = (piece[:, None] == piece).tril()  # same piece, and not later
        found = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=seen)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  shared_key: `
class SharedKeyAttention(nn.Module):
    """Many heads share one key and one value, and questions are squeezed first (multi-matrix factorization attention, Step-3)."""

    def __init__(self, width, heads, size, query):
        super().__init__()
        self.heads, self.size = heads, size
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.squeeze = nn.Sequential(nn.Linear(width, query, bias=False), nn.RMSNorm(query, eps=1e-6))
        self.query = nn.Linear(query, heads * size, bias=False)
        self.history = nn.Linear(width, 2 * size, bias=False)  # all that has to be remembered per step
        self.out = nn.Linear(heads * size, width, bias=False)

    def forward(self, x):
        batch, steps, _ = x.shape
        x = self.norm(x)
        q = self.query(self.squeeze(x)).view(batch, steps, self.heads, self.size).transpose(1, 2)
        k, v = (t.unsqueeze(1).expand(-1, self.heads, -1, -1) for t in self.history(x).chunk(2, dim=-1))
        found = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        return self.out(found.transpose(1, 2).reshape(batch, steps, -1))`,
  sigmoid_experts: `
class SigmoidExperts(nn.Module):
    """Scores each expert on its own with a sigmoid, lets the best few work, and adds one shared expert.

    At this size it is simplest to run every expert and zero the ones not picked.
    """

    def __init__(self, width, experts, active, inner, even, after):
        super().__init__()
        self.active, self.even = active, even
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.randn(experts, width, 2 * inner) * width**-0.5)
        self.down = nn.Parameter(torch.randn(experts, inner, width) * inner**-0.5)
        self.shared_up = nn.Linear(width, 2 * inner, bias=False)
        self.shared_down = nn.Linear(inner, width, bias=False)
        self.after = nn.RMSNorm(width, eps=1e-6) if after else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        scores = self.router(x).sigmoid()
        best = scores.topk(self.active, dim=-1).indices
        share = scores * torch.zeros_like(scores).scatter(-1, best, 1.0)
        if self.even:
            share = share / (share.sum(dim=-1, keepdim=True) + 1e-9)
        inside = bend(torch.einsum("btd,edf->btef", x, self.up), "swiglu")
        picked = torch.einsum("btef,efd,bte->btd", inside, self.down, share)
        return self.after(picked + self.shared_down(bend(self.shared_up(x), "swiglu")))`,
  per_layer_input: `
class PerLayerInput(nn.Module):
    """Looks every letter up in a table that belongs to this layer and adds what fits (Gemma 3n)."""

    def __init__(self, width, vocab, size):
        super().__init__()
        self.table = nn.Embedding(vocab, size)
        self.gate = nn.Linear(width, size, bias=False)
        self.expand = nn.Linear(size, width, bias=False)
        self.after = nn.RMSNorm(width, eps=1e-6)

    def forward(self, x, letters):
        wanted = nn.functional.gelu(self.gate(x), approximate="tanh")
        return x + self.after(self.expand(wanted * self.table(letters)))`,
};

export const NEWLMS_KERAS: Record<string, string> = {
  chunked_attention: `
def chunked_attention(width, heads, groups, chunk, level):
    """Causal attention with rotary positions that never looks past the start of its own piece of text (Llama 4)."""
    size = width // heads

    def even(t):  # the same size for all, without any weights
        return t / ops.sqrt(ops.mean(ops.square(t), axis=-1, keepdims=True) + 1e-6)

    def apply(x):
        steps = x.shape[1]

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q = rotate(split(layers.Dense(width, use_bias=False)(x), heads))
        k, v = (split(t, groups) for t in ops.split(layers.Dense(2 * groups * size, use_bias=False)(x), 2, axis=-1))
        k = rotate(k)
        if level:
            q, k = even(q), even(k)
        k, v = (ops.repeat(t, heads // groups, axis=1) for t in (k, v))
        piece = np.arange(steps) // chunk
        hidden = 1 - np.tril(piece[:, None] == piece)  # another piece, or later
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - (1e9 * hidden).astype("float32")
        found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
        return layers.Dense(width, use_bias=False)(ops.reshape(found, (-1, steps, width)))

    return apply`,
  shared_key: `
def shared_key_attention(width, heads, size, query):
    """Many heads share one key and one value, and questions are squeezed first (multi-matrix factorization attention, Step-3)."""

    def apply(x):
        steps = x.shape[1]

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        asked = layers.RMSNormalization(epsilon=1e-6)(layers.Dense(query, use_bias=False)(x))
        q = rotate(split(layers.Dense(heads * size, use_bias=False)(asked), heads))
        history = layers.Dense(2 * size, use_bias=False)(x)  # all that has to be remembered per step
        k, v = rotate(split(history[..., :size], 1)), split(history[..., size:], 1)
        hidden = (1e9 * np.triu(np.ones((steps, steps)), k=1)).astype("float32")
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5 - hidden
        found = ops.transpose(ops.matmul(ops.softmax(scores), v), (0, 2, 1, 3))
        return layers.Dense(width, use_bias=False)(ops.reshape(found, (-1, steps, heads * size)))

    return apply`,
  sigmoid_experts: `
def sigmoid_experts(width, experts, active, inner, even, after):
    """Scores each expert on its own with a sigmoid, lets the best few work, and adds one shared expert.

    At this size it is simplest to run every expert and zero the ones not picked.
    """

    def apply(x):
        steps = x.shape[1]
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        scores = layers.Dense(experts, activation="sigmoid", use_bias=False)(x)
        best = ops.top_k(scores, active)[1]
        share = scores * ops.max(ops.one_hot(best, experts), axis=-2)
        if even:
            share = share / (ops.sum(share, axis=-1, keepdims=True) + 1e-9)
        inside = layers.EinsumDense("btd,edf->btef", output_shape=(steps, experts, 2 * inner))(x)
        results = layers.EinsumDense("btef,efd->bted", output_shape=(steps, experts, width))(bend(inside, "swiglu"))
        picked = ops.sum(results * ops.expand_dims(share, -1), axis=2)
        shared = layers.Dense(width, use_bias=False)(bend(layers.Dense(2 * inner, use_bias=False)(x), "swiglu"))
        return layers.RMSNormalization(epsilon=1e-6)(picked + shared) if after else picked + shared

    return apply`,
  per_layer_input: `
def per_layer_input(width, vocab, size):
    """Looks every letter up in a table that belongs to this layer and adds what fits (Gemma 3n)."""

    def apply(x, letters):
        found = layers.Embedding(vocab, size, embeddings_initializer=keras.initializers.RandomNormal(stddev=1.0))(letters)
        wanted = ops.gelu(layers.Dense(size, use_bias=False)(x), approximate=True)
        return x + layers.RMSNormalization(epsilon=1e-6)(layers.Dense(width, use_bias=False)(wanted * found))

    return apply`,
};
