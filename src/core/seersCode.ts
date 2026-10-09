/** Python for the blocks in seers.ts. */
export const SEERS_TORCH: Record<string, string> = {
  tile_look: `
def tile_look(q, k, v, heads, turn=None):
    """Every tile looks at every tile. Questions and keys are turned by row and column if angles are given."""
    q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    if turn is not None:
        q, k = spin(q, turn), spin(k, turn)
    return nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def tile_turns(marks, size, slowest):
    """Angles for a square of tiles: half of each head turns with the row, half with the column."""
    places = marks.repeat_interleave(len(marks)), marks.repeat(len(marks))
    return torch.cat([angles(place, size // 2, slowest) for place in places], dim=-1)`,
  silu_gate: `
class SiluGate(nn.Module):
    """A dense part in which one half decides how much of the other gets through (SwiGLU)."""

    def __init__(self, width, inner, level=False):
        super().__init__()
        self.up, self.down = nn.Linear(width, 2 * inner), nn.Linear(inner, width)
        self.level = nn.LayerNorm(inner, eps=1e-6) if level else nn.Identity()

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(self.level(nn.functional.silu(gate) * value))`,
  self_taught: `
class SelfTaughtLayer(nn.Module):
    """Attention and a dense part, each with a volume dial that starts near zero."""

    def __init__(self, width, heads, inner, style, bias):
        super().__init__()
        self.heads = heads
        self.norm, self.volume = nn.LayerNorm(width, eps=1e-6), QuietStart(width)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=bias), nn.Linear(width, width)
        gated = nn.Sequential(nn.LayerNorm(width, eps=1e-6), SiluGate(width, inner), QuietStart(width)) if style == "swiglu" else None
        self.dense = gated or quiet_dense(width, inner)

    def forward(self, x, turn):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        x = x + self.volume(self.out(tile_look(q, k, v, self.heads, turn)))
        return x + self.dense(x)


class SelfTaughtTransformer(nn.Module):
    """The vision transformer of DINOv2, or of DINOv3 when side is given: then tiles know their place by rotation."""

    def __init__(self, width, side, depth, heads, inner, spare, style):
        super().__init__()
        self.layers = nn.ModuleList(SelfTaughtLayer(width, heads, inner, style, bias=not side) for _ in range(depth))
        self.spare = nn.Parameter(torch.randn(spare, width) * 0.02)
        turn = None
        if side:  # places run from -1 to 1, whatever the size of the picture; spare tiles do not turn
            marks = 2 * torch.pi * ((torch.arange(side) + 0.5) / side * 2 - 1)
            turn = tile_turns(marks, width // heads, 100.0)
            turn = torch.cat([torch.zeros(spare, turn.shape[1]), turn])
        self.register_buffer("turn", turn, persistent=False)

    def forward(self, x):
        x = torch.cat([self.spare.expand(len(x), -1, -1), x], dim=1)
        for layer in self.layers:
            x = layer(x, self.turn)
        return x[:, len(self.spare) :]`,
  eva_layers: `
class EvaLayer(nn.Module):
    """Attention with rotary positions, then a gated dense part with a norm inside."""

    def __init__(self, width, heads, inner, level):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.q, self.k, self.v = nn.Linear(width, width), nn.Linear(width, width, bias=False), nn.Linear(width, width)
        self.out, self.dense = nn.Linear(width, width), SiluGate(width, inner, level)

    def forward(self, x, turn):
        y = self.norm1(x)
        x = x + self.out(tile_look(self.q(y), self.k(y), self.v(y), self.heads, turn))
        return x + self.dense(self.norm2(x))


class EvaTransformer(nn.Module):
    """The vision transformer of EVA-02."""

    def __init__(self, width, side, depth, heads, inner, level):
        super().__init__()
        self.layers = nn.ModuleList(EvaLayer(width, heads, inner, level) for _ in range(depth))
        for part in self.layers.modules():
            if isinstance(part, nn.Linear):  # gated parts only did well with these starting values
                nn.init.xavier_normal_(part.weight)
        marks = torch.arange(side) * 16 / side  # every picture counts as 16 tiles wide
        self.register_buffer("turn", tile_turns(marks, width // heads, 10000.0), persistent=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x, self.turn)
        return x`,
  hiera: `
class HieraBlock(nn.Module):
    """Attention inside windows, or everywhere if window is 0. To halve the picture, only the questions shrink."""

    def __init__(self, inputs, outputs, heads, window, shrink):
        super().__init__()
        self.heads, self.window, self.step = heads, window, 2 if shrink else 1
        self.norm1, self.norm2 = nn.LayerNorm(inputs, eps=1e-6), nn.LayerNorm(outputs, eps=1e-6)
        self.qkv, self.out = nn.Linear(inputs, 3 * outputs), nn.Linear(outputs, outputs)
        self.match = nn.Linear(inputs, outputs) if inputs != outputs else None
        self.dense = nn.Sequential(nn.Linear(outputs, 4 * outputs), nn.GELU(), nn.Linear(4 * outputs, outputs))

    def pool(self, x):  # channels come last here
        return nn.functional.max_pool2d(x.permute(0, 3, 1, 2), self.step).permute(0, 2, 3, 1) if self.step > 1 else x

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        batch, height, width, _ = x.shape
        rows, cols = self.window or height, self.window or width
        down, across = height // rows, width // cols  # how many windows
        y = self.norm1(x)
        x = self.pool(self.match(y) if self.match else x)
        y = y.reshape(batch, down, rows, across, cols, -1).transpose(2, 3).flatten(0, 2)
        q, k, v = self.qkv(y).chunk(3, dim=-1)
        q, k, v = (t.flatten(1, 2).unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (self.pool(q), k, v))
        y = self.out(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        y = y.reshape(batch, down, across, rows // self.step, cols // self.step, -1).transpose(2, 3)
        x = x + y.reshape(x.shape)
        return (x + self.dense(self.norm2(x))).permute(0, 3, 1, 2)`,
  tiled_position: `
class TiledPosition(nn.Module):
    """Adds a coarse map stretched over the picture and a small one repeated in every window."""

    def __init__(self, channels, window, coarse):
        super().__init__()
        self.whole = nn.Parameter(torch.randn(1, channels, coarse, coarse) * 0.02)
        self.window = nn.Parameter(torch.randn(1, channels, window, window) * 0.02)

    def forward(self, x):
        height, width = x.shape[2:]
        size = self.window.shape[-1]
        whole = nn.functional.interpolate(self.whole, (height, width), mode="bicubic")
        return x + whole + self.window.repeat(1, 1, height // size, width // size)`,
};

export const SEERS_KERAS: Record<string, string> = {
  tile_look: `
def tile_look(q, k, v, heads, turn=None):
    """Every tile looks at every tile. Questions and keys are turned by row and column if angles are given."""
    steps, width = q.shape[1:]
    size = width // heads
    q, k, v = (ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3)) for t in (q, k, v))
    if turn is not None:
        q, k = spin(q, turn), spin(k, turn)
    share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5)
    return ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, steps, width))


def tile_turns(marks, size, slowest):
    """Angles for a square of tiles: half of each head turns with the row, half with the column."""
    places = np.repeat(marks, len(marks)), np.tile(marks, len(marks))
    return np.concatenate([angles(place, size // 2, slowest) for place in places], axis=-1)`,
  silu_gate: `
def silu_gate(inner, level=False):
    """A dense part in which one half decides how much of the other gets through (SwiGLU)."""

    def apply(x):
        gate, value = ops.split(layers.Dense(2 * inner)(x), 2, axis=-1)
        y = ops.silu(gate) * value
        return layers.Dense(x.shape[-1])(layers.LayerNormalization(epsilon=1e-6)(y) if level else y)

    return apply`,
  self_taught: `
@keras.saving.register_keras_serializable()
class NoteTiles(layers.Layer):
    """Adds a few learned tiles before the ones from the picture."""

    def __init__(self, count, **kwargs):
        super().__init__(**kwargs)
        self.count = count

    def build(self, shape):
        self.spare = self.add_weight(shape=(self.count, shape[-1]), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return ops.concatenate([ops.zeros_like(x[:, :1]) + self.spare, x], axis=1)

    def compute_output_shape(self, shape):
        return (shape[0], shape[1] + self.count, shape[2])

    def get_config(self):
        return {**super().get_config(), "count": self.count}


def self_taught_transformer(width, side, depth, heads, inner, spare, style):
    """The vision transformer of DINOv2, or of DINOv3 when side is given: then tiles know their place by rotation."""
    turn = None
    if side:  # places run from -1 to 1, whatever the size of the picture; spare tiles do not turn
        marks = 2 * np.pi * ((np.arange(side) + 0.5) / side * 2 - 1)
        turn = tile_turns(marks, width // heads, 100.0)
        turn = np.concatenate([np.zeros((spare, turn.shape[1]), "float32"), turn])

    def level(x):
        return layers.LayerNormalization(epsilon=1e-6)(x)

    def apply(x):
        x = NoteTiles(spare)(x) if spare else x
        for _ in range(depth):
            q, k, v = ops.split(layers.Dense(3 * width, use_bias=not side)(level(x)), 3, axis=-1)
            x = x + QuietStart()(layers.Dense(width)(tile_look(q, k, v, heads, turn)))
            x = x + (quiet_dense(inner)(x) if style == "gelu" else QuietStart()(silu_gate(inner)(level(x))))
        return x[:, spare:]

    return apply`,
  eva_layers: `
def eva_transformer(width, side, depth, heads, inner, level):
    """The vision transformer of EVA-02: rotary positions and a gated dense part with a norm inside."""
    turn = tile_turns(np.arange(side) * 16 / side, width // heads, 10000.0)  # every picture counts as 16 tiles wide

    def apply(x):
        for _ in range(depth):
            y = layers.LayerNormalization(epsilon=1e-6)(x)
            q, k, v = layers.Dense(width)(y), layers.Dense(width, use_bias=False)(y), layers.Dense(width)(y)
            x = x + layers.Dense(width)(tile_look(q, k, v, heads, turn))
            x = x + silu_gate(inner, level)(layers.LayerNormalization(epsilon=1e-6)(x))
        return x

    return apply`,
  hiera: `
def hiera_block(outputs, heads, window, shrink):
    """Attention inside windows, or everywhere if window is 0. To halve the picture, only the questions shrink."""
    step = 2 if shrink else 1

    def pool(x):
        return layers.MaxPooling2D(step, data_format="channels_last")(x) if shrink else x

    def split(x):
        x = ops.reshape(x, (-1, x.shape[1] * x.shape[2], heads, outputs // heads))
        return ops.transpose(x, (0, 2, 1, 3))

    def apply(x):
        height, width, inputs = x.shape[1:]
        rows, cols = window or height, window or width
        down, across = height // rows, width // cols  # how many windows
        y = layers.LayerNormalization(epsilon=1e-6)(x)
        x = pool(layers.Dense(outputs)(y) if inputs != outputs else x)
        y = ops.transpose(ops.reshape(y, (-1, down, rows, across, cols, inputs)), (0, 1, 3, 2, 4, 5))
        q, k, v = ops.split(layers.Dense(3 * outputs)(ops.reshape(y, (-1, rows, cols, inputs))), 3, axis=-1)
        q, k, v = split(pool(q)), split(k), split(v)
        share = ops.softmax(ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / (outputs // heads) ** 0.5)
        found = ops.transpose(ops.matmul(share, v), (0, 2, 1, 3))
        y = layers.Dense(outputs)(ops.reshape(found, (-1, found.shape[1], outputs)))
        y = ops.transpose(ops.reshape(y, (-1, down, across, rows // step, cols // step, outputs)), (0, 1, 3, 2, 4, 5))
        x = x + ops.reshape(y, (-1, height // step, width // step, outputs))
        y = layers.Dense(4 * outputs, activation="gelu")(layers.LayerNormalization(epsilon=1e-6)(x))
        return x + layers.Dense(outputs)(y)

    return apply`,
  tiled_position: `
@keras.saving.register_keras_serializable()
class TiledPosition(layers.Layer):
    """Adds a coarse map stretched over the picture and a small one repeated in every window."""

    def __init__(self, window, coarse, **kwargs):
        super().__init__(**kwargs)
        self.window, self.coarse = window, coarse

    def build(self, shape):
        start = keras.initializers.RandomNormal(stddev=0.02)
        self.whole = self.add_weight(shape=(1, self.coarse, self.coarse, shape[-1]), initializer=start)
        self.near = self.add_weight(shape=(1, self.window, self.window, shape[-1]), initializer=start)

    def call(self, x):
        height, width = x.shape[1:3]
        whole = ops.image.resize(ops.convert_to_tensor(self.whole), (height, width), interpolation="bicubic", data_format="channels_last")
        return x + whole + ops.tile(self.near, (1, height // self.window, width // self.window, 1))

    def get_config(self):
        return {**super().get_config(), "window": self.window, "coarse": self.coarse}`,
};
