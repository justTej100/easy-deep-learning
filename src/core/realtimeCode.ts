/** Python for the blocks in realtime.ts. */
export const REALTIME_TORCH: Record<string, string> = {
  map_encoder: `
class MapEncoder(nn.Module):
    """One transformer layer over all spots of the feature maps, as in RT-DETR."""

    def __init__(self, channels, heads, inner):
        super().__init__()
        self.look = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.dense = nn.Sequential(nn.Linear(channels, inner), nn.GELU(), nn.Linear(inner, channels))
        self.norm1, self.norm2 = nn.LayerNorm(channels), nn.LayerNorm(channels)

    def places(self, height, width, channels, device):
        """Waves that tell each spot its row and its column."""
        speed = 10000.0 ** (-torch.arange(channels // 4, device=device) / (channels // 4))
        row = (torch.arange(height, device=device)[:, None] * speed).repeat_interleave(width, dim=0)
        col = (torch.arange(width, device=device)[:, None] * speed).repeat(height, 1)
        return torch.cat([row.sin(), row.cos(), col.sin(), col.cos()], dim=1)

    def forward(self, x):
        _, channels, height, width = x.shape
        spots = x.flatten(2).transpose(1, 2)
        placed = spots + self.places(height, width, channels, x.device)
        spots = self.norm1(spots + self.look(placed, placed, spots, need_weights=False)[0])
        spots = self.norm2(spots + self.dense(spots))
        return spots.transpose(1, 2).reshape(x.shape)`,
  rep_csp: `
class RepPair(nn.Module):
    """A 3x3 and a 1x1 filter side by side; they can be folded into one after training."""

    def __init__(self, channels):
        super().__init__()
        self.wide, self.point = conv_norm(channels, channels, 3), conv_norm(channels, channels)

    def forward(self, x):
        return nn.functional.silu(self.wide(x) + self.point(x))


class RepCSPBlock(nn.Module):
    """One lane goes through foldable filters, the other passes by, as in RT-DETR."""

    def __init__(self, inputs, outputs, depth, narrow):
        super().__init__()
        inner = max(1, outputs // 2) if narrow else outputs
        self.main, self.side = conv_block(inputs, inner), conv_block(inputs, inner)
        self.pairs = nn.Sequential(*(RepPair(inner) for _ in range(depth)))
        self.out = conv_block(inner, outputs) if narrow else nn.Identity()

    def forward(self, x):
        return self.out(self.pairs(self.main(x)) + self.side(x))`,
  cspnext: `
class CSPNeXtBlock(nn.Module):
    """Half the channels go through 3x3 and large 5x5 filters, then channels are turned up or down (RTMDet)."""

    def __init__(self, inputs, outputs, depth, skip):
        super().__init__()
        half = max(1, outputs // 2)
        self.skip = skip
        self.main, self.side = conv_block(inputs, half), conv_block(inputs, half)
        self.steps = nn.ModuleList(
            nn.Sequential(conv_block(half, half, 3), conv_norm(half, half, 5, groups=half), nn.SiLU(), conv_block(half, half))
            for _ in range(depth)
        )
        self.dial, self.join = nn.Conv2d(2 * half, 2 * half, 1), conv_block(2 * half, outputs)

    def forward(self, x):
        y = self.main(x)
        for step in self.steps:
            y = y + step(y) if self.skip else step(y)
        y = torch.cat([y, self.side(x)], dim=1)
        return self.join(y * nn.functional.hardsigmoid(self.dial(y.mean((2, 3), keepdim=True))))`,
  hypergraph: `
class SpotGroups(nn.Module):
    """Sort all spots into a few loose groups, sum up each group, and report back to every spot."""

    def __init__(self, channels, edges):
        super().__init__()
        self.edges, self.scale = edges, (channels * (channels // 16)) ** -0.5
        self.main, self.side = conv_block(channels, channels), conv_block(channels, channels)
        self.centers = nn.Parameter(nn.init.xavier_uniform_(torch.empty(edges, channels)))
        self.shift = nn.Linear(2 * channels, edges * channels)  # moves the group centers to suit this picture
        self.spot, self.drop = nn.Linear(channels, channels), nn.Dropout(0.1)
        self.gather, self.report = nn.Linear(channels, channels), nn.Linear(channels, channels)
        self.join = conv_block(2 * channels, channels)

    def forward(self, x):
        maps = self.main(x)
        spots = maps.flatten(2).transpose(1, 2)
        seen = torch.cat([spots.mean(dim=1), spots.amax(dim=1)], dim=-1)
        centers = self.centers + self.shift(seen).unflatten(-1, (self.edges, -1))
        share = self.drop(self.spot(spots) @ centers.transpose(1, 2) * self.scale).softmax(dim=1)
        groups = nn.functional.gelu(self.gather(share.transpose(1, 2) @ spots))
        spots = spots + nn.functional.gelu(self.report(share @ groups))
        return self.join(torch.cat([spots.transpose(1, 2).reshape(maps.shape), self.side(x)], dim=1))


class LocalFilters(nn.Module):
    """Two rounds of small and large filters, one per channel, beside a lane that passes by."""

    def __init__(self, channels):
        super().__init__()
        half = channels // 2

        def light(kernel):
            return nn.Sequential(nn.Conv2d(half, half, kernel, padding=kernel // 2, groups=half, bias=False), conv_block(half, half))

        self.main, self.side, self.join = conv_block(channels, half), conv_block(channels, half), conv_block(2 * half, channels)
        self.steps = nn.ModuleList(nn.Sequential(light(3), light(7)) for _ in range(2))

    def forward(self, x):
        y = self.main(x)
        for step in self.steps:
            y = y + step(y)
        return self.join(torch.cat([y, self.side(x)], dim=1))


class HypergraphBlock(nn.Module):
    """Two sets of spot groups and some local filters side by side, as in YOLOv13's HyperACE."""

    def __init__(self, inputs, outputs, edges, depth):
        super().__init__()
        half = outputs // 2
        self.split, self.join = conv_block(inputs, 3 * half), conv_block((4 + depth) * half, outputs)
        self.groups1, self.groups2 = SpotGroups(half, edges), SpotGroups(half, edges)
        self.local = nn.ModuleList(LocalFilters(half) for _ in range(depth))

    def forward(self, x):
        keep, shared, near = self.split(x).chunk(3, dim=1)
        parts = [keep, self.groups1(shared), near]
        for step in self.local:
            parts.append(step(parts[-1]))
        return self.join(torch.cat([*parts, self.groups2(shared)], dim=1))`,
  tunnel: `
class GatedTunnel(nn.Module):
    """Add a second branch through one learned dial that starts at zero."""

    def __init__(self):
        super().__init__()
        self.dial = nn.Parameter(torch.zeros(1))

    def forward(self, x, extra):
        return x + self.dial * extra`,
};

export const REALTIME_KERAS: Record<string, string> = {
  map_encoder: `
def map_encoder(heads, inner):
    """One transformer layer over all spots of the feature maps, as in RT-DETR."""

    def places(height, width, channels):
        """Waves that tell each spot its row and its column."""
        speed = 10000.0 ** (-np.arange(channels // 4) / (channels // 4))
        row = np.repeat(np.arange(height)[:, None] * speed, width, axis=0)
        col = np.tile(np.arange(width)[:, None] * speed, (height, 1))
        return np.concatenate([np.sin(row), np.cos(row), np.sin(col), np.cos(col)], axis=1).astype("float32")

    def apply(x):
        _, height, width, channels = x.shape
        spots = layers.Reshape((height * width, channels))(x)
        placed = spots + places(height, width, channels)[None]
        seen = layers.MultiHeadAttention(heads, key_dim=channels // heads)(placed, spots, key=placed)
        spots = layers.LayerNormalization(epsilon=1e-5)(layers.Add()([spots, seen]))
        dense = layers.Dense(channels)(layers.Dense(inner, activation="gelu")(spots))
        spots = layers.LayerNormalization(epsilon=1e-5)(layers.Add()([spots, dense]))
        return layers.Reshape((height, width, channels))(spots)

    return apply`,
  rep_csp: `
def rep_csp_block(outputs, depth, narrow):
    """One lane goes through foldable filters, the other passes by, as in RT-DETR."""
    inner = max(1, outputs // 2) if narrow else outputs

    def apply(x):
        y = conv_block(inner)(x)
        for _ in range(depth):  # a 3x3 and a 1x1 filter that can be folded into one after training
            y = layers.Activation("silu")(layers.Add()([conv_norm(inner, 3)(y), conv_norm(inner)(y)]))
        y = layers.Add()([y, conv_block(inner)(x)])
        return conv_block(outputs)(y) if narrow else y

    return apply`,
  cspnext: `
def cspnext_block(outputs, depth, skip):
    """Half the channels go through 3x3 and large 5x5 filters, then channels are turned up or down (RTMDet)."""
    half = max(1, outputs // 2)

    def apply(x):
        y = conv_block(half)(x)
        for _ in range(depth):
            step = layers.DepthwiseConv2D(5, padding="same", use_bias=False)(conv_block(half, 3)(y))
            step = conv_block(half)(layers.Activation("silu")(layers.BatchNormalization()(step)))
            y = layers.Add()([y, step]) if skip else step
        y = layers.Concatenate()([y, conv_block(half)(x)])
        dial = layers.Conv2D(2 * half, 1)(layers.GlobalAveragePooling2D(keepdims=True)(y))
        return conv_block(outputs)(layers.Multiply()([y, ops.clip(dial / 6 + 0.5, 0, 1)]))

    return apply`,
  hypergraph: `
@keras.saving.register_keras_serializable()
class GroupCenters(layers.Layer):
    """Learned starting points of the groups, moved to suit the picture."""

    def build(self, shape):
        self.centers = self.add_weight(shape=tuple(shape[1:]), initializer="glorot_uniform")

    def call(self, x):
        return x + self.centers


def spot_groups(edges):
    """Sort all spots into a few loose groups, sum up each group, and report back to every spot."""

    def apply(x):
        _, height, width, channels = x.shape
        spots = layers.Reshape((height * width, channels))(conv_block(channels)(x))
        seen = ops.concatenate([ops.mean(spots, axis=1), ops.max(spots, axis=1)], axis=-1)
        centers = GroupCenters()(layers.Reshape((edges, channels))(layers.Dense(edges * channels)(seen)))
        scores = ops.matmul(layers.Dense(channels)(spots), ops.transpose(centers, (0, 2, 1)))
        share = ops.softmax(layers.Dropout(0.1)(scores * (channels * (channels // 16)) ** -0.5), axis=1)
        groups = layers.Dense(channels, activation="gelu")(ops.matmul(ops.transpose(share, (0, 2, 1)), spots))
        spots = layers.Add()([spots, layers.Dense(channels, activation="gelu")(ops.matmul(share, groups))])
        maps = layers.Reshape((height, width, channels))(spots)
        return conv_block(channels)(layers.Concatenate()([maps, conv_block(channels)(x)]))

    return apply


def local_filters(channels):
    """Two rounds of small and large filters, one per channel, beside a lane that passes by."""
    half = channels // 2

    def light(x, kernel):
        return conv_block(half)(layers.DepthwiseConv2D(kernel, padding="same", use_bias=False)(x))

    def apply(x):
        y = conv_block(half)(x)
        for _ in range(2):
            y = layers.Add()([y, light(light(y, 3), 7)])
        return conv_block(channels)(layers.Concatenate()([y, conv_block(half)(x)]))

    return apply


def hypergraph_block(outputs, edges, depth):
    """Two sets of spot groups and some local filters side by side, as in YOLOv13's HyperACE."""
    half = outputs // 2

    def apply(x):
        x = conv_block(3 * half)(x)
        keep, shared, near = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
        parts = [keep, spot_groups(edges)(shared), near]
        for _ in range(depth):
            parts.append(local_filters(half)(parts[-1]))
        return conv_block(outputs)(layers.Concatenate()([*parts, spot_groups(edges)(shared)]))

    return apply`,
  tunnel: `
@keras.saving.register_keras_serializable()
class GatedTunnel(layers.Layer):
    """Add a second branch through one learned dial that starts at zero."""

    def build(self, shape):
        self.dial = self.add_weight(shape=(1,), initializer="zeros")

    def call(self, both):
        return both[0] + self.dial * both[1]`,
};
