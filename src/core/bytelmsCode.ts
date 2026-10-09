/** Python for the blocks in bytelms.ts. */
export const BYTELMS_TORCH: Record<string, string> = {
  letter_patches: `
class LetterPatches(nn.Module):
    """Join every few letters into one patch, and move all patches one place later, as in MegaByte."""

    def __init__(self, width, size):
        super().__init__()
        self.size, self.start = size, nn.Parameter(torch.randn(1, 1, size * width) * 0.02)

    def forward(self, x):
        x = x.reshape(x.shape[0], x.shape[1] // self.size, -1)
        return torch.cat([self.start.expand(x.shape[0], -1, -1), x[:, :-1]], dim=1)`,
  patches_to_letters: `
class PatchesToLetters(nn.Module):
    """Cut every patch into one piece per letter and resize the pieces."""

    def __init__(self, width, features, size):
        super().__init__()
        self.size, self.resize = size, nn.Linear(width // size, features, bias=False)

    def forward(self, x):
        return self.resize(x.reshape(x.shape[0], x.shape[1] * self.size, -1))`,
  patch_local: `
class PatchLocalAttention(nn.Module):
    """Every letter looks back to the start of its own patch, as in the local model of MegaByte."""

    def __init__(self, width, heads, size):
        super().__init__()
        self.heads, self.size = heads, size
        self.norm = nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)

    def forward(self, x):
        parts = self.qkv(self.norm(x)).reshape(-1, self.size, 3, self.heads, x.shape[-1] // self.heads)
        q, k, v = parts.permute(2, 0, 3, 1, 4)  # patches are handled like separate texts
        found = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(found.transpose(1, 2).reshape(x.shape))`,
  letter_grams: `
class LetterGrams(nn.Module):
    """Average the vector of a letter and those of the groups that end with it, as in the Byte Latent Transformer."""

    def __init__(self, letters, width, longest, rows):
        super().__init__()
        self.rows, self.letter = rows, nn.Embedding(letters, width)
        self.groups = nn.ModuleList(nn.Embedding(rows, width) for _ in range(3, longest + 1))

    def forward(self, letters):
        total = self.letter(letters)
        for length, table in enumerate(self.groups, start=3):
            row = torch.zeros_like(letters)
            for back in reversed(range(length)):  # scramble the group into a row number
                row = (row * 97 + nn.functional.pad(letters, (back, 0))[:, : letters.shape[1]] + 1) % self.rows
            total = total + table(row)
        return total / (len(self.groups) + 1)`,
  words_done: `
def words_done(letters):
    """Which letters end a word (0 is a line break, 1 a space), and how many words are finished by then."""
    ends = (letters < 2).long()
    return ends, ends.cumsum(dim=1)`,
  word_patches: `
class WordPatches(nn.Module):
    """Each word asks its own letters what they say: the patches of the Byte Latent Transformer."""

    def __init__(self, width, heads, pieces):
        super().__init__()
        self.heads, self.pieces = heads, pieces
        self.start = nn.Linear(width, pieces * width, bias=False)
        self.norm1, self.norm2 = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(width, eps=1e-6)
        self.q, self.k, self.v, self.out = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, x, letters):
        batch, steps, width = x.shape
        ends, done = words_done(letters)
        word = done - ends  # a space still belongs to the word before it
        inside = word[:, None] == torch.arange(steps, device=x.device)[:, None]  # batch, words, letters
        unused = ~inside.any(dim=-1, keepdim=True)  # there is room for more words than the text has
        best = x[:, None].masked_fill(~inside[..., None], -1e9).amax(dim=2).masked_fill(unused, 0)
        ask = self.start(best).view(batch, steps, self.pieces, width)

        q = self.q(self.norm1(ask)).view(batch, steps, self.pieces, self.heads, -1)
        x = self.norm2(x)
        k, v = self.k(x).view(batch, steps, self.heads, -1), self.v(x).view(batch, steps, self.heads, -1)
        fit = torch.einsum("bwphs,bths->bhwpt", q, k) / q.shape[-1] ** 0.5
        fit = fit.masked_fill(~(inside | unused)[:, None, :, None], -1e9).softmax(dim=-1)
        found = torch.einsum("bhwpt,bths->bwphs", fit, v).flatten(-2)
        return (ask + self.out(found)).flatten(-2)`,
  words_to_letters: `
class WordsToLetters(nn.Module):
    """Every letter asks the last finished word, as in the decoder of the Byte Latent Transformer."""

    def __init__(self, width, letter_width, heads, pieces):
        super().__init__()
        self.heads, self.pieces = heads, pieces
        self.split = nn.Linear(width, pieces * letter_width, bias=False)
        self.norm1, self.norm2 = nn.RMSNorm(letter_width, eps=1e-6), nn.RMSNorm(letter_width, eps=1e-6)
        self.q, self.k, self.v, self.out = (nn.Linear(letter_width, letter_width, bias=False) for _ in range(4))

    def forward(self, words, x, letters):
        batch, steps, width = x.shape
        done = words_done(letters)[1]
        latest = (done - 1).clamp(min=0)[..., None].expand(-1, -1, words.shape[-1])
        word = self.norm2(self.split(words.gather(1, latest)).view(batch, steps, self.pieces, width))
        q = self.q(self.norm1(x)).view(batch, steps, self.heads, -1)
        k, v = (part(word).view(batch, steps, self.pieces, self.heads, -1) for part in (self.k, self.v))
        fit = (torch.einsum("bths,btphs->btph", q, k) / q.shape[-1] ** 0.5).softmax(dim=2)
        found = self.out(torch.einsum("btph,btphs->bths", fit, v).flatten(-2))
        return x + found * (done > 0)[..., None]  # nothing to ask before the first word is finished`,
  dynamic_chunks: `
class DynamicChunks(nn.Module):
    """Learn where to cut the text, and run a transformer on the chunks only, as in H-Net."""

    def __init__(self, width, layers, heads, inner):
        super().__init__()
        self.now, self.before = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.skip = nn.Linear(width, width)
        self.steps = nn.ModuleList(
            part
            for _ in range(layers)
            for part in (RotaryAttention(width, heads, groups=heads, rotary=True, gate=False), FeedForward(width, inner, "swiglu"))
        )
        self.norm = nn.RMSNorm(width, eps=1e-6)
        nn.init.eye_(self.now.weight)
        nn.init.eye_(self.before.weight)
        nn.init.zeros_(self.skip.weight)

    def forward(self, x):
        alike = nn.functional.cosine_similarity(self.now(x[:, 1:]), self.before(x[:, :-1]), dim=-1)
        cut = nn.functional.pad((1 - alike) / 2, (1, 0), value=1.0)  # 0: same as the letter before, 1: the opposite
        starts = cut >= 0.5
        # Move the first letter of every chunk to the front. What comes after them is never read.
        order = (torch.arange(x.shape[1], device=x.device) + x.shape[1] * (~starts)).argsort(dim=1)
        y = x.gather(1, order[..., None].expand_as(x))
        for step in self.steps:
            y = y + step(y)
        sure = cut.gather(1, order)[..., None]
        y = run_state(1 - sure, sure * self.norm(y))  # an unsure cut blends with the chunk before
        chunk = starts.long().cumsum(dim=1) - 1
        y = y.gather(1, chunk[..., None].expand_as(x))
        trust = torch.where(starts, cut, 1 - cut)[..., None]
        return y * (trust + (1 - trust).detach()) + self.skip(x)  # times 1, but it teaches where to cut`,
};

export const BYTELMS_KERAS: Record<string, string> = {
  letter_patches: `
@keras.saving.register_keras_serializable()
class OnePatchLater(layers.Layer):
    """Moves all patches one place later and puts a learned one in front."""

    def build(self, shape):
        self.start = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return ops.concatenate([ops.zeros_like(x[:, :1]) + self.start, x[:, :-1]], axis=1)


def letter_patches(width, size):
    """Join every few letters into one patch, and move all patches one place later, as in MegaByte."""

    def apply(x):
        return OnePatchLater()(layers.Reshape((x.shape[1] // size, size * width))(x))

    return apply`,
  patches_to_letters: `
def patches_to_letters(width, features, size):
    """Cut every patch into one piece per letter and resize the pieces."""

    def apply(x):
        x = layers.Reshape((x.shape[1] * size, width // size))(x)
        return layers.Dense(features, use_bias=False)(x)

    return apply`,
  patch_local: `
def patch_local_attention(width, heads, size):
    """Every letter looks back to the start of its own patch, as in the local model of MegaByte."""

    def apply(x):
        steps, x = x.shape[1], layers.LayerNormalization(epsilon=1e-5)(x)
        qkv = ops.reshape(layers.Dense(3 * width)(x), (-1, steps // size, size, 3, heads, width // heads))
        q, k, v = (qkv[:, :, :, i] for i in range(3))
        fit = ops.einsum("bpqhs,bpkhs->bphqk", q, k) / (width // heads) ** 0.5
        fit = ops.softmax(fit + np.triu(np.full((size, size), -1e9, dtype="float32"), 1), axis=-1)
        found = ops.einsum("bphqk,bpkhs->bpqhs", fit, v)
        return layers.Dense(width)(ops.reshape(found, (-1, steps, width)))

    return apply`,
  letter_grams: `
def letter_grams(letters, width, longest, rows):
    """Average the vector of a letter and those of the groups that end with it, as in the Byte Latent Transformer."""
    count = letters

    def apply(letters):
        letters, steps = ops.cast(letters, "int32"), letters.shape[1]
        total = layers.Embedding(count, width)(letters)
        for length in range(3, longest + 1):
            row = ops.zeros_like(letters)
            for back in reversed(range(length)):  # scramble the group into a row number
                row = (row * 97 + ops.pad(letters, ((0, 0), (back, 0)))[:, :steps] + 1) % rows
            total = total + layers.Embedding(rows, width)(row)
        return total / (longest - 1)

    return apply`,
  words_done: `
def words_done(letters):
    """Which letters end a word (0 is a line break, 1 a space), and how many words are finished by then."""
    ends = ops.cast(ops.cast(letters, "int32") < 2, "int32")
    return ends, ops.cumsum(ends, axis=1)`,
  word_patches: `
def word_patches(width, heads, pieces):
    """Each word asks its own letters what they say: the patches of the Byte Latent Transformer."""

    def dense(units):
        return layers.Dense(units, use_bias=False)

    def apply(x, letters):
        steps, size = x.shape[1], width // heads
        ends, done = words_done(letters)
        word = done - ends  # a space still belongs to the word before it
        inside = ops.equal(word[:, None, :], np.arange(steps, dtype="int32")[None, :, None])  # batch, words, letters
        unused = ops.logical_not(ops.any(inside, axis=-1, keepdims=True))  # there is room for more words than the text has
        best = ops.max(ops.where(inside[..., None], x[:, None], -1e9), axis=2)
        ask = ops.reshape(dense(pieces * width)(ops.where(unused, 0.0, best)), (-1, steps, pieces, width))

        q = ops.reshape(dense(width)(layers.RMSNormalization(epsilon=1e-6)(ask)), (-1, steps, pieces, heads, size))
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        k, v = (ops.reshape(dense(width)(x), (-1, steps, heads, size)) for _ in range(2))
        fit = ops.einsum("bwphs,bths->bhwpt", q, k) / size**0.5
        fit = ops.softmax(ops.where(ops.logical_or(inside, unused)[:, None, :, None], fit, -1e9), axis=-1)
        found = ops.reshape(ops.einsum("bhwpt,bths->bwphs", fit, v), (-1, steps, pieces, width))
        return ops.reshape(ask + dense(width)(found), (-1, steps, pieces * width))

    return apply`,
  words_to_letters: `
def words_to_letters(width, letter_width, heads, pieces):
    """Every letter asks the last finished word, as in the decoder of the Byte Latent Transformer."""

    def dense(units):
        return layers.Dense(units, use_bias=False)

    def apply(words, x, letters):
        steps, size = x.shape[1], letter_width // heads
        done = words_done(letters)[1]
        latest = ops.one_hot(ops.maximum(done - 1, 0), steps, dtype="float32")
        word = ops.reshape(dense(pieces * letter_width)(ops.matmul(latest, words)), (-1, steps, pieces, letter_width))
        word = layers.RMSNormalization(epsilon=1e-6)(word)
        q = ops.reshape(dense(letter_width)(layers.RMSNormalization(epsilon=1e-6)(x)), (-1, steps, heads, size))
        k, v = (ops.reshape(dense(letter_width)(word), (-1, steps, pieces, heads, size)) for _ in range(2))
        fit = ops.softmax(ops.einsum("bths,btphs->btph", q, k) / size**0.5, axis=2)
        found = dense(letter_width)(ops.reshape(ops.einsum("btph,btphs->bths", fit, v), (-1, steps, letter_width)))
        return x + found * ops.cast(done > 0, "float32")[..., None]  # nothing to ask before the first word is finished

    return apply`,
  dynamic_chunks: `
def dynamic_chunks(width, layers, heads, inner):
    """Learn where to cut the text, and run a transformer on the chunks only, as in H-Net."""
    dense = keras.layers.Dense

    def apply(x):
        steps = x.shape[1]
        now = dense(width, use_bias=False, kernel_initializer="identity")(x[:, 1:])
        before = dense(width, use_bias=False, kernel_initializer="identity")(x[:, :-1])
        alike = ops.sum(ops.normalize(now, axis=-1) * ops.normalize(before, axis=-1), axis=-1)
        cut = ops.pad((1 - alike) / 2, ((0, 0), (1, 0)), constant_values=1.0)  # 0: same as the letter before, 1: the opposite
        starts = ops.cast(cut >= 0.5, "int32")
        # Move the first letter of every chunk to the front. What comes after them is never read.
        order = ops.argsort(steps * (1 - starts) + np.arange(steps, dtype="int32"), axis=1)
        order = ops.one_hot(order, steps, dtype="float32")
        y = ops.matmul(order, x)
        for _ in range(layers):
            y = y + rotary_attention(width, heads, groups=heads, rotary=True, gate=False)(y)
            y = y + feed_forward(width, inner, "swiglu")(y)
        y = keras.layers.RMSNormalization(epsilon=1e-6)(y)
        sure = ops.matmul(order, cut[..., None])
        y = run_state(1 - sure, sure * y)  # an unsure cut blends with the chunk before
        y = ops.matmul(ops.one_hot(ops.cumsum(starts, axis=1) - 1, steps, dtype="float32"), y)
        trust = ops.where(starts > 0, cut, 1 - cut)[..., None]
        # Times 1, but it teaches where to cut.
        return y * (trust + ops.stop_gradient(1 - trust)) + dense(width, kernel_initializer="zeros")(x)

    return apply`,
};
