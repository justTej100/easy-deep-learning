/** Python for the blocks in worlds.ts. */
export const WORLDS_TORCH: Record<string, string> = {
  space_time: `
class FilmAttention(nn.Module):
    """Attention between the steps on the second to last axis. With past, a step only sees earlier ones."""

    def __init__(self, width, heads, level, past):
        super().__init__()
        self.heads, self.past, size = heads, past, width // heads
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.level = nn.ModuleList(nn.RMSNorm(size, eps=1e-6) if level else nn.Identity() for _ in range(2))
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(-2, -3) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(self.level[0](q), self.level[1](k), v, is_causal=self.past)
        return self.out(found.transpose(-2, -3).flatten(-2))


class SpaceTimeLayer(nn.Module):
    """Look around in the frame, look back in time at the same spot, then a dense part."""

    def __init__(self, width, heads, inner, level):
        super().__init__()
        self.space, self.time = FilmAttention(width, heads, level, past=False), FilmAttention(width, heads, level, past=True)
        self.dense = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x):  # batch, frames, tiles, width
        x = x + self.space(x)
        x = x + self.time(x.transpose(1, 2)).transpose(1, 2)
        return x + self.dense(x)


class SpaceTimeTransformer(nn.Module):
    """Splits the steps into frames and runs the spatiotemporal transformer of Genie."""

    def __init__(self, width, layers, heads, inner, frames, level):
        super().__init__()
        self.frames = frames
        self.layers = nn.Sequential(*(SpaceTimeLayer(width, heads, inner, level) for _ in range(layers)))

    def forward(self, x):
        return self.layers(x.unflatten(1, (self.frames, -1))).flatten(1, 2)`,
  frame_predictor: `
class PredictorLayer(nn.Module):
    """Attention that only sees what the mask allows, then a dense part."""

    def __init__(self, width, heads, size, inner):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * heads * size, bias=False), nn.Linear(heads * size, width)
        self.dense = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x, seen):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=seen)
        x = x + self.out(found.transpose(1, 2).flatten(2))
        return x + self.dense(x)


class FramePredictor(nn.Module):
    """Every tile sees its own frame and all earlier ones, as in DINO-WM."""

    def __init__(self, steps, width, layers, heads, size, inner, frames):
        super().__init__()
        self.layers = nn.ModuleList(PredictorLayer(width, heads, size, inner) for _ in range(layers))
        frame = torch.arange(steps) // (steps // frames)
        self.register_buffer("seen", frame[:, None] >= frame, persistent=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x, self.seen)
        return x`,
  video_rotary: `
class VideoLayer(nn.Module):
    """Every tile looks at every tile of the film, then a dense part."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width, eps=1e-6)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.dense = nn.Sequential(nn.LayerNorm(width, eps=1e-6), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x, turn):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(spin(q, turn), spin(k, turn), v)
        x = x + self.out(found.transpose(1, 2).flatten(2))
        return x + self.dense(x)


class VideoTransformer(nn.Module):
    """A vision transformer whose tiles know their frame, row and column by rotation, as in V-JEPA 2."""

    def __init__(self, steps, width, layers, heads, inner, frames, columns):
        super().__init__()
        self.layers = nn.ModuleList(VideoLayer(width, heads, inner) for _ in range(layers))
        size, tiles, place = width // heads, steps // frames, torch.arange(steps)
        part = size // 6 * 2  # numbers per direction; what is left over does not turn
        turns = [angles(p, part) for p in (place // tiles, place % tiles // columns, place % columns)]
        self.register_buffer("turn", torch.cat([*turns, torch.zeros(steps, (size - 3 * part) // 2)], dim=-1), persistent=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x, self.turn)
        return x`,
};

export const WORLDS_KERAS: Record<string, string> = {
  film_look: `
def film_look(q, k, v, heads, hidden=0.0, change=lambda q, k: (q, k)):
    """Attention between the steps on the second to last axis. What is hidden gets a huge penalty."""
    size = q.shape[-1] // heads

    def split(t):
        return ops.swapaxes(ops.reshape(t, (-1, *t.shape[1:-1], heads, size)), -2, -3)

    q, k = change(split(q), split(k))
    share = ops.softmax(ops.matmul(q, ops.swapaxes(k, -1, -2)) / size**0.5 - hidden)
    found = ops.swapaxes(ops.matmul(share, split(v)), -2, -3)
    return ops.reshape(found, (-1, *found.shape[1:-2], heads * size))


def film_dense(x, inner, epsilon=1e-6):
    """Norm, then a dense part that gets wide in the middle."""
    y = keras.layers.Dense(inner, activation="gelu")(keras.layers.LayerNormalization(epsilon=epsilon)(x))
    return keras.layers.Dense(x.shape[-1])(y)`,
  space_time: `
def space_time_transformer(layers, heads, inner, frames, level):
    """Splits the steps into frames and runs the spatiotemporal transformer of Genie."""
    dense, norm = keras.layers.Dense, keras.layers.RMSNormalization

    def even(q, k):
        return (norm(epsilon=1e-6)(q), norm(epsilon=1e-6)(k)) if level else (q, k)

    def look(x, hidden=0.0):
        width = x.shape[-1]
        y = dense(3 * width)(keras.layers.LayerNormalization(epsilon=1e-6)(x))
        return dense(width)(film_look(*ops.split(y, 3, axis=-1), heads, hidden, even))

    def apply(x):
        steps, width = x.shape[1:]
        later = np.triu(np.full((frames, frames), 1e9, "float32"), k=1)
        x = ops.reshape(x, (-1, frames, steps // frames, width))
        for _ in range(layers):
            x = x + look(x)  # around in the frame
            x = x + ops.swapaxes(look(ops.swapaxes(x, 1, 2), later), 1, 2)  # back in time at the same spot
            x = x + film_dense(x, inner)
        return ops.reshape(x, (-1, steps, width))

    return apply`,
  frame_predictor: `
def frame_predictor(layers, heads, size, inner, frames):
    """Every tile sees its own frame and all earlier ones, as in DINO-WM."""

    def apply(x):
        steps, width = x.shape[1:]
        frame = np.arange(steps) // (steps // frames)
        later = np.where(frame[:, None] >= frame, 0, 1e9).astype("float32")
        for _ in range(layers):
            y = keras.layers.Dense(3 * heads * size, use_bias=False)(keras.layers.LayerNormalization(epsilon=1e-5)(x))
            x = x + keras.layers.Dense(width)(film_look(*ops.split(y, 3, axis=-1), heads, later))
            x = x + film_dense(x, inner, 1e-5)
        return x

    return apply`,
  video_rotary: `
def video_transformer(layers, heads, inner, frames, columns):
    """A vision transformer whose tiles know their frame, row and column by rotation, as in V-JEPA 2."""

    def apply(x):
        steps, width = x.shape[1:]
        size, tiles, place = width // heads, steps // frames, np.arange(steps)
        part = size // 6 * 2  # numbers per direction; what is left over does not turn
        turns = [angles(p, part) for p in (place // tiles, place % tiles // columns, place % columns)]
        turn = np.concatenate([*turns, np.zeros((steps, (size - 3 * part) // 2), "float32")], axis=-1)
        for _ in range(layers):
            y = keras.layers.Dense(3 * width)(keras.layers.LayerNormalization(epsilon=1e-6)(x))
            y = film_look(*ops.split(y, 3, axis=-1), heads, change=lambda q, k: (spin(q, turn), spin(k, turn)))
            x = x + keras.layers.Dense(width)(y)
            x = x + film_dense(x, inner)
        return x

    return apply`,
};
