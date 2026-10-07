/** Python for the blocks in pyramids.ts. */
export const PYRAMIDS_TORCH: Record<string, string> = {
  pyramid_look: `
def look_up(q, k, v, heads):
    """Compare every question with every key and add up the values that fit."""
    q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    return nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def norm_dense(width, inner):
    """Norm and a dense part that is wider in the middle."""
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))


def on_maps(layer, x):
    """Use a filter on maps whose channels come last."""
    return layer(x.movedim(-1, 1)).movedim(1, -1)`,
  pyramid_tiles: `
def cut_tiles(x, high, wide):
    """Cut maps into tiles of this size: one list of spots per tile. Channels come last."""
    batch, height, width, channels = x.shape
    x = x.reshape(batch, height // high, high, width // wide, wide, channels).transpose(2, 3)
    return x.reshape(-1, high * wide, channels)


def join_tiles(x, high, wide, height, width):
    """Put the tiles back together."""
    x = x.reshape(-1, height // high, width // wide, high, wide, x.shape[-1]).transpose(2, 3)
    return x.reshape(-1, height, width, x.shape[-1])`,
  pvt_stage: `
class PVTBlock(nn.Module):
    """Every tile looks at a shrunken copy of the maps, then a dense part."""

    def __init__(self, width, heads, shrink, inner):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.small = nn.Conv2d(width, width, shrink, shrink) if shrink > 1 else None
        self.level = nn.LayerNorm(width) if shrink > 1 else nn.Identity()
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.dense = norm_dense(width, inner)

    def forward(self, x):
        y = self.norm(x)
        copy = self.level(on_maps(self.small, y) if self.small else y)
        k, v = self.kv(copy).flatten(1, 2).chunk(2, dim=-1)
        x = x + self.out(look_up(self.q(y).flatten(1, 2), k, v, self.heads)).reshape(x.shape)
        return x + self.dense(x)


class PVTStage(nn.Module):
    """Cut the maps into tiles, add learned places, then run a few blocks, as in PVT."""

    def __init__(self, inputs, outputs, patch, heads, shrink, layers, ratio, size):
        super().__init__()
        self.tiles, self.level = nn.Conv2d(inputs, outputs, patch, patch), nn.LayerNorm(outputs)
        self.place = nn.Parameter(torch.randn(*size, outputs) * 0.02)
        self.blocks = nn.Sequential(*(PVTBlock(outputs, heads, shrink, ratio * outputs) for _ in range(layers)))

    def forward(self, x):
        x = self.level(self.tiles(x).movedim(1, -1)) + self.place
        return self.blocks(x).movedim(-1, 1)`,
  cvt_stage: `
class CvTBlock(nn.Module):
    """Attention whose questions, keys and values come out of small filters, then a dense part."""

    def __init__(self, width, heads, skip):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.near = nn.ModuleList(conv_norm(width, width, 3, step, groups=width) for step in (1, skip, skip))
        self.make = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.out, self.dense = nn.Linear(width, width), norm_dense(width, 4 * width)

    def forward(self, x):
        y = self.norm(x)
        q, k, v = (make(on_maps(near, y)).flatten(1, 2) for near, make in zip(self.near, self.make))
        x = x + self.out(look_up(q, k, v, self.heads)).reshape(x.shape)
        return x + self.dense(x)


class CvTStage(nn.Module):
    """Shrink the maps with overlapping filters, then run a few blocks, as in CvT."""

    def __init__(self, inputs, outputs, kernel, stride, heads, skip, layers):
        super().__init__()
        self.tiles, self.level = nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2), nn.LayerNorm(outputs)
        self.blocks = nn.Sequential(*(CvTBlock(outputs, heads, skip) for _ in range(layers)))

    def forward(self, x):
        return self.blocks(self.level(self.tiles(x).movedim(1, -1))).movedim(-1, 1)`,
  cswin_stage: `
class CSWinBlock(nn.Module):
    """Half of the heads look along columns, half along rows, then a dense part."""

    def __init__(self, width, heads, stripe, size):
        super().__init__()
        height, across = size
        whole = stripe == height == across  # the stripe covers everything, so one direction is enough
        self.shapes = [size] if whole else [(height, stripe), (stripe, across)]
        self.heads, part = 2 * heads // len(self.shapes), width // len(self.shapes)
        self.norm, self.qkv, self.out = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.near = nn.ModuleList(nn.Conv2d(part, part, 3, padding=1, groups=part) for _ in self.shapes)
        self.dense = norm_dense(width, 4 * width)

    def forward(self, x):
        parts = zip(*(t.chunk(len(self.shapes), dim=-1) for t in self.qkv(self.norm(x)).chunk(3, dim=-1)))
        seen = []
        for part, (high, wide), near in zip(parts, self.shapes, self.near):
            q, k, v = (cut_tiles(t, high, wide) for t in part)
            place = on_maps(near, v.unflatten(1, (high, wide))).flatten(1, 2)  # tells spots where they are
            seen.append(join_tiles(look_up(q, k, v, self.heads) + place, high, wide, *x.shape[1:3]))
        x = x + self.out(torch.cat(seen, dim=-1))
        return x + self.dense(x)


class CSWinStage(nn.Module):
    """Shrink the maps, then look around in cross-shaped windows, as in CSWin."""

    def __init__(self, inputs, outputs, kernel, stride, heads, stripe, layers, size):
        super().__init__()
        self.tiles, self.level = nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2), nn.LayerNorm(outputs)
        self.blocks = nn.Sequential(*(CSWinBlock(outputs, heads, stripe, size) for _ in range(layers)))

    def forward(self, x):
        return self.blocks(self.level(self.tiles(x).movedim(1, -1))).movedim(-1, 1)`,
  davit_stage: `
class DaViTBlock(nn.Module):
    """Spots look at spots inside a window. Without a window, channels look at channels."""

    def __init__(self, width, heads, window=None):
        super().__init__()
        self.heads, self.window = heads, window
        self.near1, self.near2 = (nn.Conv2d(width, width, 3, padding=1, groups=width) for _ in range(2))
        self.norm, self.qkv, self.out = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.dense = norm_dense(width, 4 * width)

    def forward(self, x):
        x = x + on_maps(self.near1, x)  # tells spots where they are
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        if self.window:
            size = self.window, self.window
            q, k, v = (cut_tiles(t, *size) for t in (q, k, v))
            found = join_tiles(look_up(q, k, v, self.heads), *size, *x.shape[1:3])
        else:
            q, k, v = (t.flatten(1, 2).unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
            share = (k.transpose(-1, -2) @ v / k.shape[-1] ** 0.5).softmax(dim=-1)  # channels by channels
            found = (q @ share.transpose(-1, -2)).transpose(1, 2).reshape(x.shape)
        x = x + self.out(found)
        x = x + on_maps(self.near2, x)
        return x + self.dense(x)


class DaViTStage(nn.Module):
    """Shrink the maps, then take turns between spots and channels, as in DaViT."""

    def __init__(self, inputs, outputs, kernel, stride, heads, window, layers):
        super().__init__()
        self.tiles = nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2 if kernel % 2 else 0)
        self.level = nn.LayerNorm(outputs)
        self.blocks = nn.Sequential(*(DaViTBlock(outputs, heads, size) for _ in range(layers) for size in (window, None)))

    def forward(self, x):
        return self.blocks(self.level(self.tiles(x).movedim(1, -1))).movedim(-1, 1)`,
};

export const PYRAMIDS_KERAS: Record<string, string> = {
  pyramid_dense: `
def norm_dense(inner):
    """Norm and a dense part that is wider in the middle."""

    def apply(x):
        y = layers.Dense(inner, activation="gelu")(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Dense(x.shape[-1])(y)

    return apply


def as_list(x):
    """Put the spots of all rows into one long list."""
    return ops.reshape(x, (-1, x.shape[1] * x.shape[2], x.shape[3]))


def as_maps(x, height, width):
    """Lay a list of spots out in rows again."""
    return ops.reshape(x, (-1, height, width, x.shape[-1]))`,
  pyramid_tiles: `
def cut_tiles(x, high, wide):
    """Cut maps into tiles of this size: one list of spots per tile."""
    _, height, width, channels = x.shape
    x = ops.reshape(x, (-1, height // high, high, width // wide, wide, channels))
    return ops.reshape(ops.transpose(x, (0, 1, 3, 2, 4, 5)), (-1, high * wide, channels))


def join_tiles(x, high, wide, height, width):
    """Put the tiles back together."""
    channels = x.shape[-1]
    x = ops.reshape(x, (-1, height // high, width // wide, high, wide, channels))
    return ops.reshape(ops.transpose(x, (0, 1, 3, 2, 4, 5)), (-1, height, width, channels))`,
  pvt_stage: `
def pvt_stage(outputs, patch, heads, shrink, layers_in_row, ratio):
    """Cut the maps into tiles, add learned places, then let tiles look at a smaller copy, as in PVT."""

    def look(x):
        copy = x
        if shrink > 1:
            copy = layers.LayerNormalization(epsilon=1e-5)(layers.Conv2D(outputs, shrink, strides=shrink)(x))
        k, v = ops.split(as_list(layers.Dense(2 * outputs)(copy)), 2, axis=-1)
        found = attend(as_list(layers.Dense(outputs)(x)), k, v, heads)
        return as_maps(layers.Dense(outputs)(found), *x.shape[1:3])

    def apply(x):
        x = layers.LayerNormalization(epsilon=1e-5)(layers.Conv2D(outputs, patch, strides=patch)(x))
        x = as_maps(LearnedPosition()(as_list(x)), *x.shape[1:3])
        for _ in range(layers_in_row):
            x = x + look(layers.LayerNormalization(epsilon=1e-5)(x))
            x = x + norm_dense(ratio * outputs)(x)
        return x

    return apply`,
  cvt_stage: `
def cvt_stage(outputs, kernel, stride, heads, skip, layers_in_row):
    """Shrink the maps, then run attention that starts with small filters, as in CvT."""

    def make(x, step):
        x = layers.DepthwiseConv2D(3, strides=step, padding="same", use_bias=False)(x)
        return as_list(layers.Dense(outputs)(layers.BatchNormalization()(x)))

    def look(x):
        found = attend(make(x, 1), make(x, skip), make(x, skip), heads)
        return as_maps(layers.Dense(outputs)(found), *x.shape[1:3])

    def apply(x):
        x = layers.LayerNormalization(epsilon=1e-5)(layers.Conv2D(outputs, kernel, strides=stride, padding="same")(x))
        for _ in range(layers_in_row):
            x = x + look(layers.LayerNormalization(epsilon=1e-5)(x))
            x = x + norm_dense(4 * outputs)(x)
        return x

    return apply`,
  cswin_stage: `
def cswin_stage(outputs, kernel, stride, heads, stripe, layers_in_row):
    """Shrink the maps, then look around in cross-shaped windows, as in CSWin."""

    def look(x):
        height, width = x.shape[1:3]
        whole = stripe == height == width  # the stripe covers everything, so one direction is enough
        shapes = [(height, width)] if whole else [(height, stripe), (stripe, width)]
        parts = ops.split(layers.Dense(3 * outputs)(x), 3 * len(shapes), axis=-1)
        seen = []
        for i, (high, wide) in enumerate(shapes):
            q, k, v = (cut_tiles(t, high, wide) for t in parts[i :: len(shapes)])
            place = as_list(layers.DepthwiseConv2D(3, padding="same")(as_maps(v, high, wide)))  # tells spots where they are
            seen.append(join_tiles(attend(q, k, v, 2 * heads // len(shapes)) + place, high, wide, height, width))
        return layers.Dense(outputs)(ops.concatenate(seen, axis=-1))

    def apply(x):
        x = layers.LayerNormalization(epsilon=1e-5)(layers.Conv2D(outputs, kernel, strides=stride, padding="same")(x))
        for _ in range(layers_in_row):
            x = x + look(layers.LayerNormalization(epsilon=1e-5)(x))
            x = x + norm_dense(4 * outputs)(x)
        return x

    return apply`,
  davit_stage: `
def davit_stage(outputs, kernel, stride, heads, window, layers_in_row):
    """Shrink the maps, then take turns between spots and channels, as in DaViT."""

    def look_at_spots(q, k, v):
        height, width = q.shape[1:3]
        q, k, v = (cut_tiles(t, window, window) for t in (q, k, v))
        return join_tiles(attend(q, k, v, heads), window, window, height, width)

    def look_at_channels(q, k, v):
        height, width = q.shape[1:3]
        size = outputs // heads
        q, k, v = (ops.transpose(ops.reshape(t, (-1, height * width, heads, size)), (0, 2, 1, 3)) for t in (q, k, v))
        share = ops.softmax(ops.matmul(ops.transpose(k, (0, 1, 3, 2)), v) / size**0.5)  # channels by channels
        found = ops.matmul(q, ops.transpose(share, (0, 1, 3, 2)))
        return ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, height, width, outputs))

    def apply(x):
        x = layers.Conv2D(outputs, kernel, strides=stride, padding="same" if kernel % 2 else "valid")(x)
        x = layers.LayerNormalization(epsilon=1e-5)(x)
        for look in [look_at_spots, look_at_channels] * layers_in_row:
            x = x + layers.DepthwiseConv2D(3, padding="same")(x)  # tells spots where they are
            y = layers.Dense(3 * outputs)(layers.LayerNormalization(epsilon=1e-5)(x))
            x = x + layers.Dense(outputs)(look(*ops.split(y, 3, axis=-1)))
            x = x + layers.DepthwiseConv2D(3, padding="same")(x)
            x = x + norm_dense(4 * outputs)(x)
        return x

    return apply`,
};
