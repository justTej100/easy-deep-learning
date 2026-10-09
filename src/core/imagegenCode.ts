/** Python for the blocks in imagegen.ts. */
export const IMAGEGEN_TORCH: Record<string, string> = {
  parallel_stream: `
class ParallelStreamLayer(nn.Module):
    """Attention and the dense part side by side, with one table in and one table out."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads, self.sizes = heads, [width, width, width, inner]
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.level = nn.ModuleList(nn.RMSNorm(width // heads, eps=1e-6) for _ in range(2))
        self.up, self.down = nn.Linear(width, 3 * width + inner), nn.Linear(width + inner, width)

    def forward(self, x, turn):
        *qkv, wide = self.up(self.norm(x)).split(self.sizes, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in qkv)
        q, k = spin(self.level[0](q), turn), spin(self.level[1](k), turn)
        found = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return x + self.down(torch.cat([found, nn.functional.gelu(wide, approximate="tanh")], dim=-1))


class ParallelStream(nn.Module):
    """The single-stream blocks of FLUX.1. Tiles know their row and column by rotation."""

    def __init__(self, width, side, layers, heads, inner):
        super().__init__()
        self.layers = nn.ModuleList(ParallelStreamLayer(width, heads, inner) for _ in range(layers))
        place, half = torch.arange(side * side), width // heads // 2  # half of each head turns with the row, half with the column
        self.register_buffer("turn", torch.cat([angles(place // side, half), angles(place % side, half)], dim=-1), persistent=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x, self.turn)
        return x`,
  sana_block: `
class SanaLayer(nn.Module):
    """Linear attention, then a gated dense part with a small filter inside (Mix-FFN)."""

    def __init__(self, width, side, heads, inner):
        super().__init__()
        self.side, self.heads = side, heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width)
        self.up, self.down = nn.Conv2d(width, 2 * inner, 1), nn.Conv2d(inner, width, 1, bias=False)
        self.near = nn.Conv2d(2 * inner, 2 * inner, 3, padding=1, groups=2 * inner)

    def look(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = q.relu(), k.relu()
        summary = k.transpose(-1, -2) @ v  # one small table for the whole picture
        total = q @ k.sum(dim=-2, keepdim=True).transpose(-1, -2)
        return self.out((q @ summary / (total + 1e-6)).transpose(1, 2).flatten(2))

    def think(self, x):
        x = x.transpose(1, 2).unflatten(2, (self.side, self.side))
        x, gate = self.near(nn.functional.silu(self.up(x))).chunk(2, dim=1)  # also tells tiles where they are
        return self.down(x * nn.functional.silu(gate)).flatten(2).transpose(1, 2)

    def forward(self, x):
        x = x + self.look(self.norm1(x))
        return x + self.think(self.norm2(x))


class SanaTransformer(nn.Module):
    """A row of SANA blocks, without the part that reads the text."""

    def __init__(self, width, side, layers, heads, inner):
        super().__init__()
        self.layers = nn.Sequential(*(SanaLayer(width, side, heads, inner) for _ in range(layers)))

    def forward(self, x):
        return self.layers(x)`,
  space_to_channel: `
class SpaceToChannelDown(nn.Module):
    """Fold pixels into channels, with a shortcut that needs no weights, as in DC-AE."""

    def __init__(self, inputs, outputs, factor):
        super().__init__()
        self.outputs, self.fold = outputs, nn.PixelUnshuffle(factor)
        self.conv = nn.Conv2d(inputs, outputs // factor**2, 3, padding=1)

    def forward(self, x):
        shortcut = self.fold(x).unflatten(1, (self.outputs, -1)).mean(dim=2)  # average groups of channels
        return self.fold(self.conv(x)) + shortcut`,
  channel_to_space: `
class ChannelToSpaceUp(nn.Module):
    """Unfold channels into pixels, with a shortcut that needs no weights, as in DC-AE."""

    def __init__(self, inputs, outputs, factor):
        super().__init__()
        self.copies, self.unfold = outputs * factor**2 // inputs, nn.PixelShuffle(factor)
        self.conv = nn.Conv2d(inputs, outputs * factor**2, 3, padding=1)

    def forward(self, x):
        return self.unfold(self.conv(x) + x.repeat_interleave(self.copies, dim=1))`,
  titok_encoder: `
class TiTokEncoder(nn.Module):
    """Squeeze a picture into a few codes that belong to no particular spot, as in TiTok."""

    def __init__(self, width, tokens, codes, size, layers, heads, inner):
        super().__init__()
        self.start = nn.Parameter(torch.randn(tokens, width) * 0.02)
        self.before, self.after = nn.LayerNorm(width), nn.LayerNorm(width)
        self.layers = nn.Sequential(*(nn.TransformerEncoderLayer(width, heads, inner, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(layers)))
        self.small, self.codebook = nn.Linear(width, size), Codebook(size, codes)

    def forward(self, x):
        steps = x.shape[1]
        x = torch.cat([x, self.start.expand(x.shape[0], -1, -1)], dim=1)
        x = self.small(self.after(self.layers(self.before(x))[:, steps:]))  # keep the learned vectors, drop the tiles
        x = nn.functional.rms_norm(x, x.shape[-1:], eps=1e-6)  # only the direction decides which code is closest
        return self.codebook(x.transpose(1, 2).unsqueeze(2)).squeeze(2).transpose(1, 2)`,
  titok_decoder: `
class TiTokDecoder(nn.Module):
    """Fill empty tiles by letting them look at the codes, as in TiTok."""

    def __init__(self, tokens, size, tiles, width, layers, heads, inner):
        super().__init__()
        self.tiles, self.wide = tiles, nn.Linear(size, width)
        self.empty = nn.Parameter(torch.randn(1, width) * 0.02)
        self.place = nn.Parameter(torch.randn(tiles + tokens, width) * 0.02)
        self.before, self.after = nn.LayerNorm(width), nn.LayerNorm(width)
        self.layers = nn.Sequential(*(nn.TransformerEncoderLayer(width, heads, inner, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(layers)))

    def forward(self, x):
        x = torch.cat([self.empty.expand(x.shape[0], self.tiles, -1), self.wide(x)], dim=1) + self.place
        return self.after(self.layers(self.before(x))[:, : self.tiles])`,
};

export const IMAGEGEN_KERAS: Record<string, string> = {
  parallel_stream: `
def parallel_stream(side, layers, heads, inner):
    """The single-stream blocks of FLUX.1: attention and the dense part side by side."""

    def apply(x):
        steps, width = x.shape[1:]
        size, place = width // heads, np.arange(side * side)
        turn = np.concatenate([angles(place // side, size // 2), angles(place % side, size // 2)], axis=-1)  # by row and by column

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3))

        for _ in range(layers):
            y = keras.layers.Dense(3 * width + inner)(keras.layers.LayerNormalization(epsilon=1e-6)(x))
            q, k, v, wide = ops.split(y, [width, 2 * width, 3 * width], axis=-1)
            q, k = (spin(keras.layers.RMSNormalization(epsilon=1e-6)(split(t)), turn) for t in (q, k))
            share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5)
            found = ops.reshape(ops.transpose(ops.matmul(share, split(v)), (0, 2, 1, 3)), (-1, steps, width))
            x = x + keras.layers.Dense(width)(ops.concatenate([found, ops.gelu(wide, approximate=True)], axis=-1))
        return x

    return apply`,
  sana_block: `
def sana_transformer(side, layers, heads, inner):
    """A row of SANA blocks: linear attention, then a gated dense part with a small filter inside (Mix-FFN)."""
    dense = keras.layers.Dense

    def look(x):
        steps, width = x.shape[1:]
        parts = ops.split(dense(3 * width, use_bias=False)(x), 3, axis=-1)
        q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3)) for t in parts)
        q, k = ops.relu(q), ops.relu(k)
        summary = ops.matmul(ops.transpose(k, (0, 1, 3, 2)), v)  # one small table for the whole picture
        total = ops.matmul(q, ops.transpose(ops.sum(k, axis=2, keepdims=True), (0, 1, 3, 2)))
        found = ops.matmul(q, summary) / (total + 1e-6)
        return dense(width)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    def think(x):
        steps, width = x.shape[1:]
        x = dense(2 * inner, activation="silu")(ops.reshape(x, (-1, side, side, width)))
        x, gate = ops.split(keras.layers.DepthwiseConv2D(3, padding="same")(x), 2, axis=-1)  # also tells tiles where they are
        return ops.reshape(dense(width, use_bias=False)(x * ops.silu(gate)), (-1, steps, width))

    def apply(x):
        for _ in range(layers):
            for part in (look, think):
                x = x + part(keras.layers.LayerNormalization(epsilon=1e-6)(x))
        return x

    return apply`,
  space_to_channel: `
def space_to_channel_down(outputs, factor):
    """Fold pixels into channels, with a shortcut that needs no weights, as in DC-AE."""

    def fold(x):
        high, wide, channels = x.shape[1] // factor, x.shape[2] // factor, x.shape[3]
        x = ops.reshape(x, (-1, high, factor, wide, factor, channels))
        return ops.reshape(ops.transpose(x, (0, 1, 3, 5, 2, 4)), (-1, high, wide, channels * factor**2))

    def apply(x):
        shortcut = fold(x)
        groups = shortcut.shape[-1] // outputs
        shortcut = ops.mean(ops.reshape(shortcut, (-1, *shortcut.shape[1:3], outputs, groups)), axis=-1)
        return fold(layers.Conv2D(outputs // factor**2, 3, padding="same")(x)) + shortcut

    return apply`,
  channel_to_space: `
def channel_to_space_up(outputs, factor):
    """Unfold channels into pixels, with a shortcut that needs no weights, as in DC-AE."""

    def apply(x):
        high, wide, channels = x.shape[1:]
        y = layers.Conv2D(outputs * factor**2, 3, padding="same")(x) + ops.repeat(x, outputs * factor**2 // channels, axis=-1)
        y = ops.transpose(ops.reshape(y, (-1, high, wide, outputs, factor, factor)), (0, 1, 4, 2, 5, 3))
        return ops.reshape(y, (-1, high * factor, wide * factor, outputs))

    return apply`,
  titok_layers: `
def titok_layers(x, layers, heads, inner):
    """Plain transformer layers in which everything looks at everything."""

    def level(x):
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    width, x = x.shape[-1], level(x)
    for _ in range(layers):
        q, k, v = ops.split(keras.layers.Dense(3 * width)(level(x)), 3, axis=-1)
        x = x + keras.layers.Dense(width)(attend(q, k, v, heads))
        x = x + keras.layers.Dense(width)(keras.layers.Dense(inner, activation="gelu")(level(x)))
    return x`,
  titok_encoder: `
def titok_encoder(tokens, codes, size, layers, heads, inner):
    """Squeeze a picture into a few codes that belong to no particular spot, as in TiTok."""

    def apply(x):
        steps, width = x.shape[1:]
        x = ops.concatenate([x, LearnedStart(tokens, width)(x)], axis=1)
        x = titok_layers(x, layers, heads, inner)[:, steps:]  # keep the learned vectors, drop the tiles
        x = keras.layers.Dense(size)(keras.layers.LayerNormalization(epsilon=1e-5)(x))
        x = x / ops.sqrt(ops.mean(ops.square(x), axis=-1, keepdims=True) + 1e-6)  # only the direction decides which code is closest
        return Codebook(codes)(x)

    return apply`,
  titok_decoder: `
def titok_decoder(tiles, width, layers, heads, inner):
    """Fill empty tiles by letting them look at the codes, as in TiTok."""

    def apply(x):
        empty = LearnedStart(1, width)(x) + LearnedStart(tiles, width)(x)  # the same everywhere, plus its place
        codes = keras.layers.Dense(width)(x) + LearnedStart(x.shape[1], width)(x)
        x = titok_layers(ops.concatenate([empty, codes], axis=1), layers, heads, inner)[:, :tiles]
        return keras.layers.LayerNormalization(epsilon=1e-5)(x)

    return apply`,
};
