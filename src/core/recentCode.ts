/** Python for the blocks in recent.ts. */

export const RECENT_TORCH: Record<string, string> = {
  spin: `
def spin(x, angle):
    """Turn each pair of numbers in x by its angle."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1).flatten(-2)


def angles(places, size, slowest=10000.0):
    """One angle per pair for every place: the first pairs turn fast, the last ones slowly (RoPE)."""
    return places[:, None] * slowest ** (-torch.arange(0, size, 2, device=places.device) / size)`,
  canon: `
class Canon(nn.Module):
    """Add a learned blend of the last few steps, channel by channel."""

    def __init__(self, width, kernel):
        super().__init__()
        self.blend = nn.Conv1d(width, width, kernel, padding=kernel - 1, groups=width, bias=False)

    def forward(self, x):
        return x + self.blend(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)`,
  mamba3: `
class Mamba3(nn.Module):
    """Mamba-2 with a state that also turns, fed by two neighboring steps at a time.

    Worked out for all steps at once, like attention.
    """

    def __init__(self, width, heads, state, expand):
        super().__init__()
        wide = width * expand
        self.heads, self.wide = heads, wide
        self.sizes = [wide, wide, state, state, heads, heads, heads, state // 4]
        self.norm, self.level = nn.RMSNorm(width, eps=1e-6), nn.ModuleList(nn.RMSNorm(state, eps=1e-6) for _ in range(2))
        self.up, self.down = nn.Linear(width, sum(self.sizes), bias=False), nn.Linear(wide, width, bias=False)
        start = 10 ** (torch.rand(heads) * 2 - 3)  # step sizes between 0.001 and 0.1
        self.pace = nn.Parameter(torch.log(torch.expm1(start)))
        self.lean = nn.Parameter(torch.ones(2, heads, 1, state))
        self.direct = nn.Parameter(torch.ones(heads, 1, 1))

    def forward(self, x):
        batch, steps, _ = x.shape
        gate, x, write, read, pace, fade, share, turn = self.up(self.norm(x)).split(self.sizes, dim=-1)
        x = x.reshape(batch, steps, self.heads, -1).transpose(1, 2)
        pace = nn.functional.softplus(pace + self.pace).transpose(1, 2)
        fade = torch.where(fade >= 0, 1 + fade, 1 / (1 - fade.clamp(max=0))).transpose(1, 2)  # always above zero
        share = share.sigmoid().transpose(1, 2)  # how much of a step is written now; the rest waits for the next one

        # Half of the state turns: compare it by angle, as rotary attention does.
        turn, half = turn.cumsum(dim=1).unsqueeze(1), 2 * turn.shape[-1]
        write, read = (level(t).unsqueeze(1) + lean for level, t, lean in zip(self.level, (write, read), self.lean))
        write, read = (torch.cat([spin(t[..., :half], turn), t[..., half:]], dim=-1) for t in (write, read))
        faded = (pace * fade).cumsum(dim=-1)
        faded = (faded.unsqueeze(-1) - faded.unsqueeze(-2)).clamp(min=0)  # how much fades between any two steps
        match = (read @ write.transpose(-1, -2) * torch.exp(-faded)).tril()

        now, late = share * pace, nn.functional.pad((1 - share) * pace, (0, 1))[..., 1:]
        found = match @ (x * now.unsqueeze(-1)) + match.tril(-1) @ (x * late.unsqueeze(-1)) + self.direct * x
        return self.down(found.transpose(1, 2).reshape(batch, steps, self.wide) * nn.functional.silu(gate))`,
  engram: `
class Engram(nn.Module):
    """Look up the last few letters in tables and add what is found, if it fits (DeepSeek's Engram)."""

    def __init__(self, width, grams, tables, rows, size):
        super().__init__()
        self.lengths = [length for length in range(2, grams + 1) for _ in range(tables)]
        self.rows, found = rows, len(self.lengths) * size
        # Every table scrambles the letters in its own way, so mix-ups in one are rarely repeated in another.
        self.register_buffer("odd", 2 * torch.randint(1, 8000, (len(self.lengths), grams)) + 1)
        self.table = nn.Parameter(torch.randn(len(self.lengths), rows, size) * 0.02)
        self.key, self.value = nn.Linear(found, width), nn.Linear(found, width)
        self.level = nn.ModuleList(nn.RMSNorm(width, eps=1e-6) for _ in range(3))
        self.recent = nn.Conv1d(width, width, 4, padding=3 * grams, dilation=grams, groups=width, bias=False)

    def forward(self, x, letters):
        steps, found = x.shape[1], []
        for table, odd, length in zip(self.table, self.odd, self.lengths):
            row = letters * odd[0]
            for back in range(1, length):
                row = row ^ (nn.functional.pad(letters, (back, 0))[:, :steps] * odd[back])
            found.append(table[row % self.rows])
        found = torch.cat(found, dim=-1)
        fit = (self.level[0](x) * self.level[1](self.key(found))).sum(dim=-1, keepdim=True) / x.shape[-1] ** 0.5
        fit = torch.sigmoid(fit.sign() * fit.abs().clamp(min=1e-6).sqrt())
        found = fit * self.value(found)
        recent = self.recent(self.level[2](found).transpose(1, 2))[..., :steps].transpose(1, 2)
        return x + found + nn.functional.silu(recent)`,
  compressed: `
class CompressedAttention(nn.Module):
    """The latest steps in full, everything before as one summary per block, as in DeepSeek-V4."""

    def __init__(self, width, heads, size, block, recent, query, overlap):
        super().__init__()
        self.heads, self.size, self.block, self.recent, self.overlap = heads, size, block, recent, overlap
        kept = 2 * size if overlap else size
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Sequential(nn.Linear(width, query, bias=False), nn.RMSNorm(query, eps=1e-6), nn.Linear(query, heads * size, bias=False))
        self.store = nn.Sequential(nn.Linear(width, size, bias=False), nn.RMSNorm(size, eps=1e-6))  # key and value in one
        self.parts, self.weigh = nn.Linear(width, kept, bias=False), nn.Linear(width, kept, bias=False)
        self.place, self.level = nn.Parameter(torch.zeros(block, kept)), nn.RMSNorm(size, eps=1e-6)
        self.nothing = nn.Parameter(torch.zeros(heads))  # lets a head look at nothing at all
        self.out = nn.Linear(heads * size, width, bias=False)

    def summarize(self, x):
        """One entry per block: a weighted average, with separate weights for every channel."""
        batch, steps, _ = x.shape
        fill = (0, 0, 0, -steps % self.block)
        parts = nn.functional.pad(self.parts(x), fill).unflatten(1, (-1, self.block))
        weigh = nn.functional.pad(self.weigh(x), fill).unflatten(1, (-1, self.block)) + self.place
        if self.overlap:  # the first half of the channels comes from the block before
            before, parts = parts.chunk(2, dim=-1)
            lead, weigh = weigh.chunk(2, dim=-1)
            before = nn.functional.pad(before, (0, 0, 0, 0, 1, 0))[:, :-1]
            lead = nn.functional.pad(lead, (0, 0, 0, 0, 1, 0), value=float("-inf"))[:, :-1]
            parts, weigh = torch.cat([before, parts], dim=2), torch.cat([lead, weigh], dim=2)
        return self.level((parts * weigh.softmax(dim=2)).sum(dim=2))

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        place = torch.arange(steps, device=x.device)
        turn = angles(place, self.size)
        q = self.query(x).view(batch, steps, self.heads, self.size).transpose(1, 2)
        q = spin(nn.functional.rms_norm(q, (self.size,), eps=1e-6), turn)
        blocks = self.summarize(x)
        starts = torch.arange(blocks.shape[1], device=x.device) * self.block
        kv = torch.cat([spin(self.store(x), turn), spin(blocks, angles(starts, self.size))], dim=1).unsqueeze(1)

        back = place[:, None] - place
        seen = torch.cat([(back >= 0) & (back < self.recent), starts + self.block <= place[:, None] + 1], dim=1)  # only finished blocks
        scores = (q @ kv.transpose(-1, -2) / self.size**0.5).masked_fill(~seen, float("-inf"))
        nothing = self.nothing.view(1, -1, 1, 1).expand(batch, -1, steps, 1)
        share = torch.cat([scores, nothing], dim=-1).softmax(dim=-1)[..., :-1]
        found = spin(share @ kv, -turn)  # turn back, so only the distance counts
        return self.out(found.transpose(1, 2).reshape(batch, steps, -1))`,
  streams: `
class StreamControl(nn.Module):
    """Decides what a layer reads from the streams, where it writes, and how the streams mix."""

    def __init__(self, width, streams, mix):
        super().__init__()
        self.streams, self.mix = streams, mix
        self.sizes = [streams, streams] + ([streams * streams] if mix else [])
        self.dials = nn.Linear(streams * width, sum(self.sizes))
        self.scale = nn.Parameter(torch.full((len(self.sizes),), 1.0 if mix else 0.01))
        nn.init.normal_(self.dials.weight, std=0.02)
        nn.init.zeros_(self.dials.bias)
        if not mix:  # start as a plain network with one skip connection
            nn.init.constant_(self.dials.bias[:streams], -torch.tensor(streams - 1.0).log().item())

    def forward(self, x):
        flat = nn.functional.rms_norm(x.flatten(-2), (x.shape[-1] * self.streams,), eps=1e-6)
        dials = nn.functional.linear(flat, self.dials.weight).split(self.sizes, dim=-1)
        dials = [dial * scale + lean for dial, scale, lean in zip(dials, self.scale, self.dials.bias.split(self.sizes))]
        read = (dials[0].sigmoid().unsqueeze(-1) * x).sum(dim=-2)
        if self.mix:
            share = dials[2].unflatten(-1, (self.streams, self.streams)).softmax(dim=-1)
            for _ in range(20):  # make every row and every column add up to one, so nothing grows
                share = share / share.sum(dim=-2, keepdim=True)
                share = share / share.sum(dim=-1, keepdim=True)
            x = share @ x
        return read, x, 2 * dials[1].sigmoid().unsqueeze(-1)


class HyperStreams(nn.Module):
    """Transformer layers with several skip connections side by side (manifold-constrained hyper-connections)."""

    def __init__(self, width, layers, streams, heads, inner, mix):
        super().__init__()
        self.streams = streams
        steps = [part for _ in range(layers) for part in (RotaryAttention(width, heads, groups=heads, rotary=True, gate=False), FeedForward(width, inner, "swiglu"))]
        self.steps = nn.ModuleList(steps)
        self.control = nn.ModuleList(StreamControl(width, streams, mix) for _ in steps)
        self.last, self.scale = nn.Linear(streams * width, streams), nn.Parameter(torch.ones(1))
        nn.init.normal_(self.last.weight, std=0.02)
        nn.init.zeros_(self.last.bias)

    def forward(self, x):
        x = x.unsqueeze(-2).repeat(1, 1, self.streams, 1)
        for step, control in zip(self.steps, self.control):
            read, x, write = control(x)
            x = x + write * step(read).unsqueeze(-2)
        flat = nn.functional.rms_norm(x.flatten(-2), (x.shape[-1] * self.streams,), eps=1e-6)
        share = torch.sigmoid(nn.functional.linear(flat, self.last.weight) * self.scale + self.last.bias)
        return (share.unsqueeze(-1) * x).sum(dim=-2)`,
  looped: `
class LoopedTransformer(nn.Module):
    """The same few layers, run over the text several times, as in Ouro."""

    def __init__(self, width, loops, layers, heads, inner):
        super().__init__()
        self.loops = loops
        self.steps = nn.ModuleList(
            part
            for _ in range(layers)
            for part in (RotaryAttention(width, heads, groups=heads, rotary=True, gate=False, after=True), FeedForward(width, inner, "swiglu", after=True))
        )
        self.norm = nn.RMSNorm(width, eps=1e-6)

    def forward(self, x):
        for _ in range(self.loops):  # same weights every round
            for step in self.steps:
                x = x + step(x)
            x = self.norm(x)
        return x`,
  reasoner: `
def level(x):
    """Scale every step to a typical size of one. Nothing to learn here."""
    return nn.functional.rms_norm(x, (x.shape[-1],), eps=1e-6)


class ReasonerLayer(nn.Module):
    """Attention in both directions, then a gated dense part."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.up, self.down = nn.Linear(width, 2 * inner, bias=False), nn.Linear(inner, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v)
        x = level(x + self.out(found.transpose(1, 2).reshape(batch, steps, width)))
        gate, value = self.up(x).chunk(2, dim=-1)
        return level(x + self.down(nn.functional.silu(gate) * value))


class RecursiveReasoner(nn.Module):
    """One small network that improves its notes and its answer in turns (Tiny Recursive Model)."""

    def __init__(self, width, heads, inner, think, rounds):
        super().__init__()
        self.think, self.rounds = think, rounds
        self.net = nn.Sequential(ReasonerLayer(width, heads, inner), ReasonerLayer(width, heads, inner))
        self.register_buffer("start", torch.randn(2, width))  # the first answer and the first notes, never trained

    def round(self, x, answer, notes):
        for _ in range(self.think):
            notes = self.net(notes + answer + x)
        return self.net(answer + notes), notes

    def forward(self, x):
        answer, notes = (start.expand_as(x) for start in self.start)
        with torch.no_grad():  # only the last round is trained
            for _ in range(self.rounds - 1):
                answer, notes = self.round(x, answer, notes)
        return self.round(x, answer, notes)[0]`,
  picture: `
class PictureLayer(nn.Module):
    """Attention between all tiles, then a dense part."""

    def __init__(self, width, heads, inner, style, quiet):
        super().__init__()
        plain = style == "gelu"
        self.heads, self.style = heads, style
        self.norm = nn.ModuleList(nn.RMSNorm(width, eps=1e-6) for _ in range(2))
        self.level = nn.ModuleList(nn.RMSNorm(width // heads, eps=1e-6) for _ in range(2))
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, inner if plain else 2 * inner, bias=plain), nn.Linear(inner, width, bias=plain)
        self.volume = nn.Parameter(torch.full((2, width), 1e-4)) if quiet else (1.0, 1.0)

    def forward(self, x, turn):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm[0](x)).chunk(3, dim=-1))
        q, k = spin(self.level[0](q), turn), spin(self.level[1](k), turn)
        found = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, steps, width)
        x = x + self.volume[0] * self.out(found)
        return x + self.volume[1] * self.down(bend(self.up(self.norm[1](x)), self.style))


class PictureTransformer(nn.Module):
    """A vision transformer with the upgrades of ViT-5: rows and columns by rotation, spare tiles, a quiet start."""

    def __init__(self, width, side, layers, heads, inner, registers, style, quiet):
        super().__init__()
        self.layers = nn.ModuleList(PictureLayer(width, heads, inner, style, quiet) for _ in range(layers))
        self.spare = nn.Parameter(torch.randn(registers, width) * 0.02)

        def turns(count, columns, slowest):  # half of each head turns with the row, half with the column
            place = torch.arange(count)
            return torch.cat([angles(p, width // heads // 2, slowest) for p in (place // columns, place % columns)], dim=-1)

        columns = max(1, round(registers**0.5))
        self.register_buffer("turn", torch.cat([turns(side * side, side, 10000.0), turns(registers, columns, 100.0)]), persistent=False)

    def forward(self, x):
        steps = x.shape[1]
        x = torch.cat([x, self.spare.expand(x.shape[0], -1, -1)], dim=1)
        for layer in self.layers:
            x = layer(x, self.turn)
        return x[:, :steps]`,
  unpatchify: `
class Unpatchify(nn.Module):
    """Turn every step into a square of pixels and lay the squares out as a picture."""

    def __init__(self, width, size, picture):
        super().__init__()
        self.size, self.picture = size, picture
        self.draw = nn.Linear(width, size * size * picture[0])

    def forward(self, x):
        channels, height, width = self.picture
        x = self.draw(x).view(-1, height // self.size, width // self.size, self.size, self.size, channels)
        return x.permute(0, 5, 1, 3, 2, 4).reshape(-1, channels, height, width)`,
  mamba_vision: `
class MambaVisionMixer(nn.Module):
    """One half runs through a state, the other only looks at its neighbors, as in MambaVision."""

    def __init__(self, width, state):
        super().__init__()
        half, rank = width // 2, -(-width // 16)
        self.sizes = [rank, state, state]
        self.norm = nn.LayerNorm(width)
        self.up, self.down = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.near = nn.Conv1d(width, width, 3, padding=1, groups=width, bias=False)  # sees both sides, unlike Mamba
        self.choose, self.pace = nn.Linear(half, rank + 2 * state, bias=False), nn.Linear(rank, half)
        with torch.no_grad():  # start with step sizes between 0.001 and 0.1
            self.pace.bias.copy_(torch.log(torch.expm1(10 ** (torch.rand(half) * 2 - 3))))
        self.fade = nn.Parameter(torch.arange(1.0, state + 1).log().repeat(half, 1))
        self.direct = nn.Parameter(torch.ones(half))

    def forward(self, x):
        x = nn.functional.silu(self.near(self.up(self.norm(x)).transpose(1, 2)).transpose(1, 2))
        x, beside = x.chunk(2, dim=-1)
        pace, write, read = self.choose(x).split(self.sizes, dim=-1)
        pace = nn.functional.softplus(self.pace(pace)).unsqueeze(-1)
        memory = run_state(torch.exp(-pace * self.fade.exp()), pace * write.unsqueeze(2) * x.unsqueeze(-1))
        found = (memory * read.unsqueeze(2)).sum(dim=-1) + self.direct * x
        return self.down(torch.cat([found, beside], dim=-1))`,
  area_attention: `
class AreaBlock(nn.Module):
    """Attention inside wide strips of the picture, then a dense part."""

    def __init__(self, channels, heads, areas):
        super().__init__()
        self.heads, self.areas = heads, areas
        self.ask, self.out = conv_norm(channels, 3 * channels), conv_norm(channels, channels)
        self.place = conv_norm(channels, channels, 7, groups=channels)  # tells spots where they are
        self.dense = nn.Sequential(conv_block(channels, 2 * channels), conv_norm(2 * channels, channels))

    def look(self, x):
        batch, channels, height, width = x.shape
        qkv = self.ask(x)
        # strips are cut from top to bottom, each one as wide as the picture
        q, k, v = qkv.view(batch, 3, self.heads, channels // self.heads, self.areas, -1).permute(1, 0, 4, 2, 5, 3)
        found = nn.functional.scaled_dot_product_attention(q, k, v)
        found = found.permute(0, 2, 4, 1, 3).reshape(batch, channels, height, width)
        return self.out(found + self.place(qkv.chunk(3, dim=1)[2]))

    def forward(self, x):
        x = x + self.look(x)
        return x + self.dense(x)


class AreaAttention(nn.Module):
    """Rounds of area attention at half the channels; the result of every round is kept, as in YOLOv12."""

    def __init__(self, inputs, outputs, heads, depth, areas):
        super().__init__()
        half = max(1, outputs // 2)
        self.squeeze, self.join = conv_block(inputs, half), conv_block((1 + depth) * half, outputs)
        self.rounds = nn.ModuleList(nn.Sequential(AreaBlock(half, heads, areas), AreaBlock(half, heads, areas)) for _ in range(depth))

    def forward(self, x):
        parts = [self.squeeze(x)]
        for step in self.rounds:
            parts.append(step(parts[-1]))
        return self.join(torch.cat(parts, dim=1))`,
};

export const RECENT_KERAS: Record<string, string> = {
  spin: `
def spin(x, angle):
    """Turn each pair of numbers in x by its angle."""
    a, b = x[..., 0::2], x[..., 1::2]
    turned = ops.stack([a * ops.cos(angle) - b * ops.sin(angle), a * ops.sin(angle) + b * ops.cos(angle)], axis=-1)
    return ops.reshape(turned, (-1, *x.shape[1:]))


def angles(places, size, slowest=10000.0):
    """One angle per pair for every place: the first pairs turn fast, the last ones slowly (RoPE)."""
    return (np.asarray(places)[:, None] * slowest ** (-np.arange(0, size, 2) / size)).astype("float32")`,
  canon: `
def canon(width, kernel):
    """Add a learned blend of the last few steps, channel by channel."""

    def apply(x):
        return x + layers.DepthwiseConv1D(kernel, use_bias=False)(layers.ZeroPadding1D((kernel - 1, 0))(x))

    return apply`,
  mamba3: `
@keras.saving.register_keras_serializable()
class TurningState(layers.Layer):
    """A running state that fades and turns, worked out for all steps at once like attention."""

    def __init__(self, heads, state, **kwargs):
        super().__init__(**kwargs)
        self.heads, self.state = heads, state

    def build(self, *shapes):
        start = 10 ** (np.random.rand(self.heads) * 2 - 3)  # step sizes between 0.001 and 0.1
        self.pace = self.add_weight(shape=(self.heads,), initializer="zeros")
        self.pace.assign(np.log(np.expm1(start)))
        self.lean = self.add_weight(shape=(2, self.heads, 1, self.state), initializer="ones")
        self.direct = self.add_weight(shape=(self.heads, 1, 1), initializer="ones")

    def call(self, x, write, read, pace, fade, share, turn):
        steps, wide = x.shape[1:]
        x = ops.transpose(ops.reshape(x, (-1, steps, self.heads, wide // self.heads)), (0, 2, 1, 3))
        fade = ops.where(fade >= 0, 1 + fade, 1 / (1 - ops.minimum(fade, 0)))  # always above zero
        pace, fade, share = (ops.transpose(t, (0, 2, 1)) for t in (ops.softplus(pace + self.pace), fade, ops.sigmoid(share)))

        # Half of the state turns: compare it by angle, as rotary attention does.
        turn, half = ops.expand_dims(ops.cumsum(turn, axis=1), 1), 2 * turn.shape[-1]

        def place(t, lean):
            t = ops.expand_dims(t, 1) + lean
            return ops.concatenate([spin(t[..., :half], turn), t[..., half:]], axis=-1)

        write, read = place(write, self.lean[0]), place(read, self.lean[1])
        faded = ops.cumsum(pace * fade, axis=-1)
        faded = ops.maximum(ops.expand_dims(faded, -1) - ops.expand_dims(faded, -2), 0)  # how much fades between any two steps
        match = ops.tril(ops.matmul(read, ops.transpose(write, (0, 1, 3, 2))) * ops.exp(-faded))
        now, late = share * pace, ops.pad(((1 - share) * pace)[..., 1:], ((0, 0), (0, 0), (0, 1)))
        found = ops.matmul(match, x * ops.expand_dims(now, -1)) + ops.matmul(ops.tril(match, k=-1), x * ops.expand_dims(late, -1))
        return ops.reshape(ops.transpose(found + self.direct * x, (0, 2, 1, 3)), (-1, steps, wide))


def mamba3(width, heads, state, expand):
    """Mamba-2 with a state that also turns, fed by two neighboring steps at a time."""
    wide = width * expand
    sizes = [wide, wide, state, state, heads, heads, heads, state // 4]

    def apply(x):
        x = layers.Dense(sum(sizes), use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x))
        gate, x, write, read, *rest = ops.split(x, np.cumsum(sizes)[:-1].tolist(), axis=-1)
        write, read = (layers.RMSNormalization(epsilon=1e-6)(t) for t in (write, read))
        return layers.Dense(width, use_bias=False)(TurningState(heads, state)(x, write, read, *rest) * ops.silu(gate))

    return apply`,
  engram: `
@keras.saving.register_keras_serializable()
class PhraseTables(layers.Layer):
    """Finds the row of the last few letters in every table and returns what is stored there."""

    def __init__(self, grams, tables, rows, size, **kwargs):
        super().__init__(**kwargs)
        self.grams, self.tables, self.rows, self.size = grams, tables, rows, size
        self.lengths = [length for length in range(2, grams + 1) for _ in range(tables)]
        # Every table scrambles the letters in its own way, so mix-ups in one are rarely repeated in another.
        self.odd = (2 * np.random.default_rng(0).integers(1, 8000, (len(self.lengths), grams)) + 1).tolist()

    def build(self, shape):
        start = keras.initializers.RandomNormal(stddev=0.02)
        self.table = self.add_weight(shape=(len(self.lengths) * self.rows, self.size), initializer=start)

    def call(self, letters):
        letters, steps, found = ops.cast(letters, "int32"), letters.shape[1], []
        for i, length in enumerate(self.lengths):
            row = letters * self.odd[i][0]
            for back in range(1, length):
                row = ops.bitwise_xor(row, ops.pad(letters, ((0, 0), (back, 0)))[:, :steps] * self.odd[i][back])
            found.append(ops.take(self.table, row % self.rows + i * self.rows, axis=0))
        return ops.concatenate(found, axis=-1)

    def get_config(self):
        return {**super().get_config(), "grams": self.grams, "tables": self.tables, "rows": self.rows, "size": self.size}


def engram(width, grams, tables, rows, size):
    """Look up the last few letters in tables and add what is found, if it fits (DeepSeek's Engram)."""

    def level(x):
        return layers.RMSNormalization(epsilon=1e-6)(x)

    def apply(x, letters):
        found = PhraseTables(grams, tables, rows, size)(letters)
        fit = ops.sum(level(x) * level(layers.Dense(width)(found)), axis=-1, keepdims=True) / width**0.5
        fit = ops.sigmoid(ops.sign(fit) * ops.sqrt(ops.maximum(ops.abs(fit), 1e-6)))
        found = fit * layers.Dense(width)(found)
        recent = layers.ZeroPadding1D((3 * grams, 0))(level(found))
        return x + found + layers.DepthwiseConv1D(4, dilation_rate=grams, use_bias=False, activation="silu")(recent)

    return apply`,
  compressed: `
@keras.saving.register_keras_serializable()
class PlaceBias(layers.Layer):
    """A learned starting score for every place in a block."""

    def build(self, shape):
        self.place = self.add_weight(shape=shape[2:], initializer="zeros")

    def call(self, x):
        return x + self.place


@keras.saving.register_keras_serializable()
class OrNothing(layers.Layer):
    """Softmax with one more choice, so a head can look at nothing at all."""

    def build(self, shape):
        self.nothing = self.add_weight(shape=(shape[1], 1, 1), initializer="zeros")

    def call(self, scores):
        return ops.softmax(ops.concatenate([scores, ops.zeros_like(scores[..., :1]) + self.nothing], axis=-1))[..., :-1]


def compressed_attention(width, heads, size, block, recent, query, overlap):
    """The latest steps in full, everything before as one summary per block, as in DeepSeek-V4."""

    def level(x):
        return layers.RMSNormalization(epsilon=1e-6)(x)

    def summarize(x):
        """One entry per block: a weighted average, with separate weights for every channel."""
        blocks, kept = -(-x.shape[1] // block), 2 * size if overlap else size
        x = layers.ZeroPadding1D((0, blocks * block - x.shape[1]))(x)
        parts, weigh = (layers.Reshape((blocks, block, kept))(layers.Dense(kept, use_bias=False)(x)) for _ in range(2))
        weigh = PlaceBias()(weigh)
        if overlap:  # the first half of the channels comes from the block before
            before = ops.pad(parts[..., :size], ((0, 0), (1, 0), (0, 0), (0, 0)))[:, :-1]
            lead = ops.pad(weigh[..., :size], ((0, 0), (1, 0), (0, 0), (0, 0)), constant_values=-1e9)[:, :-1]
            parts = ops.concatenate([before, parts[..., size:]], axis=2)
            weigh = ops.concatenate([lead, weigh[..., size:]], axis=2)
        return level(ops.sum(parts * ops.softmax(weigh, axis=2), axis=2))

    def apply(x):
        steps = x.shape[1]
        x, place = level(x), np.arange(steps)
        turn = angles(place, size)
        q = layers.Dense(heads * size, use_bias=False)(level(layers.Dense(query, use_bias=False)(x)))
        q = ops.transpose(ops.reshape(q, (-1, steps, heads, size)), (0, 2, 1, 3))
        q = spin(q / ops.sqrt(ops.mean(ops.square(q), axis=-1, keepdims=True) + 1e-6), turn)
        blocks = summarize(x)
        starts = np.arange(blocks.shape[1]) * block
        stored = level(layers.Dense(size, use_bias=False)(x))  # key and value in one
        kv = ops.expand_dims(ops.concatenate([spin(stored, turn), spin(blocks, angles(starts, size))], axis=1), 1)

        back = place[:, None] - place
        seen = np.concatenate([(back >= 0) & (back < recent), starts + block <= place[:, None] + 1], axis=1)  # only finished blocks
        scores = ops.matmul(q, ops.transpose(kv, (0, 1, 3, 2))) / size**0.5
        share = OrNothing()(scores - (1e9 * ~seen).astype("float32"))
        found = spin(ops.matmul(share, kv), -turn)  # turn back, so only the distance counts
        return layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, heads * size)))

    return apply`,
  streams: `
@keras.saving.register_keras_serializable()
class StreamControl(layers.Layer):
    """Decides what a layer reads from the streams, where it writes, and how the streams mix."""

    def __init__(self, kind, **kwargs):  # "mix", "apart", or "last" for the final sum
        super().__init__(**kwargs)
        self.kind = kind

    def build(self, shape):
        streams, width = shape[-2:]
        self.sizes = {"mix": [streams, streams, streams * streams], "apart": [streams, streams], "last": [streams]}[self.kind]
        lean = np.zeros(sum(self.sizes), dtype="float32")
        if self.kind == "apart":  # start as a plain network with one skip connection
            lean[:streams] = -np.log(streams - 1)
        self.dials = self.add_weight(shape=(streams * width, len(lean)), initializer=keras.initializers.RandomNormal(stddev=0.02))
        self.lean = self.add_weight(shape=lean.shape, initializer="zeros")
        self.lean.assign(lean)
        self.scale = self.add_weight(shape=(len(self.sizes),), initializer=keras.initializers.Constant(0.01 if self.kind == "apart" else 1.0))

    def call(self, x):
        steps, streams, width = x.shape[1:]
        flat = ops.reshape(x, (-1, steps, streams * width))
        flat = flat / ops.sqrt(ops.mean(ops.square(flat), axis=-1, keepdims=True) + 1e-6)
        scale = ops.take(self.scale, np.repeat(np.arange(len(self.sizes)), self.sizes), axis=0)  # one for each kind of dial
        dials = ops.matmul(flat, self.dials) * scale + self.lean
        read = ops.sum(ops.expand_dims(ops.sigmoid(dials[..., :streams]), -1) * x, axis=-2)
        if self.kind == "last":
            return read
        if self.kind == "mix":
            share = ops.softmax(ops.reshape(dials[..., 2 * streams :], (-1, steps, streams, streams)))
            for _ in range(20):  # make every row and every column add up to one, so nothing grows
                share = share / ops.sum(share, axis=-2, keepdims=True)
                share = share / ops.sum(share, axis=-1, keepdims=True)
            x = ops.matmul(share, x)
        return read, x, 2 * ops.expand_dims(ops.sigmoid(dials[..., streams : 2 * streams]), -1)


def hyper_streams(width, layers, streams, heads, inner, mix):
    """Transformer layers with several skip connections side by side (manifold-constrained hyper-connections)."""

    def apply(x):
        x = ops.repeat(ops.expand_dims(x, -2), streams, axis=-2)
        for _ in range(layers):
            for step in (rotary_attention(width, heads, groups=heads, rotary=True, gate=False), feed_forward(width, inner, "swiglu")):
                read, x, write = StreamControl("mix" if mix else "apart")(x)
                x = x + write * ops.expand_dims(step(read), -2)
        return StreamControl("last")(x)

    return apply`,
  looped: `
def looped_transformer(width, loops, layers, heads, inner):
    """The same few layers, run over the text several times, as in Ouro."""

    def apply(x):
        start = y = keras.Input(x.shape[1:])
        for _ in range(layers):
            y = y + rotary_attention(width, heads, groups=heads, rotary=True, gate=False, after=True)(y)
            y = y + feed_forward(width, inner, "swiglu", after=True)(y)
        block = keras.Model(start, keras.layers.RMSNormalization(epsilon=1e-6)(y))
        for _ in range(loops):  # same weights every round
            x = block(x)
        return x

    return apply`,
  reasoner: `
@keras.saving.register_keras_serializable()
class FixedStart(layers.Layer):
    """The first answer and the first notes. They are random and never trained."""

    def build(self, shape):
        self.start = self.add_weight(shape=(2, shape[-1]), initializer=keras.initializers.RandomNormal(stddev=1.0), trainable=False)

    def call(self, x):
        return ops.zeros_like(x) + self.start[0], ops.zeros_like(x) + self.start[1]


def level(x):
    """Scale every step to a typical size of one. Nothing to learn here."""
    return x / ops.sqrt(ops.mean(ops.square(x), axis=-1, keepdims=True) + 1e-6)


def recursive_reasoner(width, heads, inner, think, rounds):
    """One small network that improves its notes and its answer in turns (Tiny Recursive Model)."""

    def layer(x):
        steps = x.shape[1]
        q, k, v = (
            ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3))
            for t in ops.split(layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1)
        )
        share = ops.softmax(ops.matmul(rotate(q), ops.transpose(rotate(k), (0, 1, 3, 2))) / (width // heads) ** 0.5)
        found = ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, steps, width))
        x = level(x + layers.Dense(width, use_bias=False)(found))
        gate, value = ops.split(layers.Dense(2 * inner, use_bias=False)(x), 2, axis=-1)
        return level(x + layers.Dense(width, use_bias=False)(ops.silu(gate) * value))

    def apply(x):
        start = keras.Input(x.shape[1:])
        net = keras.Model(start, layer(layer(start)))  # the same small network everywhere below
        answer, notes = FixedStart()(x)
        for turn in range(rounds):
            if turn == rounds - 1:  # only the last round is trained
                answer, notes = ops.stop_gradient(answer), ops.stop_gradient(notes)
            for _ in range(think):
                notes = net(notes + answer + x)
            answer = net(answer + notes)
        return answer

    return apply`,
  picture: `
@keras.saving.register_keras_serializable()
class SpareTiles(layers.Layer):
    """Adds a few learned tiles after the ones from the picture."""

    def __init__(self, count, **kwargs):
        super().__init__(**kwargs)
        self.count = count

    def build(self, shape):
        self.spare = self.add_weight(shape=(self.count, shape[-1]), initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return ops.concatenate([x, ops.zeros_like(x[:, :1]) + self.spare], axis=1)


@keras.saving.register_keras_serializable()
class TileVolume(layers.Layer):
    """One dial per channel that starts near zero (LayerScale)."""

    def build(self, shape):
        self.dial = self.add_weight(shape=shape[-1:], initializer=keras.initializers.Constant(1e-4))

    def call(self, x):
        return x * self.dial


def picture_transformer(width, side, layers, heads, inner, registers, style, quiet):
    """A vision transformer with the upgrades of ViT-5: rows and columns by rotation, spare tiles, a quiet start."""
    size, plain = width // heads, style == "gelu"

    def turns(count, columns, slowest):  # half of each head turns with the row, half with the column
        place = np.arange(count)
        return np.concatenate([angles(p, size // 2, slowest) for p in (place // columns, place % columns)], axis=-1)

    turn = np.concatenate([turns(side * side, side, 10000.0), turns(registers, max(1, round(registers**0.5)), 100.0)])

    def level(x):
        return keras.layers.RMSNormalization(epsilon=1e-6)(x)

    def look(x):
        steps = x.shape[1]
        q, k, v = (
            ops.transpose(ops.reshape(t, (-1, steps, heads, size)), (0, 2, 1, 3))
            for t in ops.split(keras.layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1)
        )
        share = ops.softmax(ops.matmul(spin(level(q), turn), ops.transpose(spin(level(k), turn), (0, 1, 3, 2))) / size**0.5)
        return keras.layers.Dense(width)(ops.reshape(ops.transpose(ops.matmul(share, v), (0, 2, 1, 3)), (-1, steps, width)))

    def think(x):
        return keras.layers.Dense(width, use_bias=plain)(bend(keras.layers.Dense(inner if plain else 2 * inner, use_bias=plain)(x), style))

    def apply(x):
        x = SpareTiles(registers)(x) if registers else x
        for _ in range(layers):
            for part in (look, think):
                x = x + (TileVolume()(part(level(x))) if quiet else part(level(x)))
        return x[:, : side * side]

    return apply`,
  unpatchify: `
def unpatchify(width, size, picture):
    """Turn every step into a square of pixels and lay the squares out as a picture."""
    channels, high, wide = picture

    def apply(x):
        x = layers.Dense(size * size * channels)(x)
        x = ops.reshape(x, (-1, high // size, wide // size, size, size, channels))
        return ops.reshape(ops.transpose(x, (0, 1, 3, 2, 4, 5)), (-1, high, wide, channels))

    return apply`,
  mamba_vision: `
@keras.saving.register_keras_serializable()
class HalfState(layers.Layer):
    """A running state that decides what to write and how fast to forget."""

    def __init__(self, state, rank, **kwargs):
        super().__init__(**kwargs)
        self.state, self.rank = state, rank

    def build(self, shape):
        half, near = shape[-1], keras.initializers.GlorotUniform()
        self.choose = self.add_weight(shape=(half, self.rank + 2 * self.state), initializer=near)
        self.pace = self.add_weight(shape=(self.rank, half), initializer=near)
        self.start = self.add_weight(shape=(half,), initializer="zeros")
        self.start.assign(np.log(np.expm1(10 ** (np.random.rand(half) * 2 - 3))))  # step sizes between 0.001 and 0.1
        self.fade = self.add_weight(shape=(half, self.state), initializer="zeros")
        self.fade.assign(np.tile(np.log(np.arange(1, self.state + 1)), (half, 1)))
        self.direct = self.add_weight(shape=(half,), initializer="ones")

    def call(self, x):
        pace, write, read = ops.split(ops.matmul(x, self.choose), [self.rank, self.rank + self.state], axis=-1)
        pace = ops.expand_dims(ops.softplus(ops.matmul(pace, self.pace) + self.start), -1)
        memory = run_state(ops.exp(-pace * ops.exp(self.fade)), pace * ops.expand_dims(write, 2) * ops.expand_dims(x, -1))
        return ops.sum(memory * ops.expand_dims(read, 2), axis=-1) + self.direct * x

    def get_config(self):
        return {**super().get_config(), "state": self.state, "rank": self.rank}


def mamba_vision_mixer(width, state):
    """One half runs through a state, the other only looks at its neighbors, as in MambaVision."""

    def apply(x):
        x = layers.Dense(width, use_bias=False)(layers.LayerNormalization(epsilon=1e-5)(x))
        x = layers.DepthwiseConv1D(3, padding="same", use_bias=False, activation="silu")(x)  # sees both sides, unlike Mamba
        found = HalfState(state, -(-width // 16))(x[..., : width // 2])
        return layers.Dense(width, use_bias=False)(ops.concatenate([found, x[..., width // 2 :]], axis=-1))

    return apply`,
  area_attention: `
def area_attention(outputs, heads, depth, areas):
    """Rounds of attention inside wide strips of the picture; the result of every round is kept, as in YOLOv12."""
    half = max(1, outputs // 2)

    def look(x):
        _, height, width, _ = x.shape

        def split(t):  # strips are cut from top to bottom, each one as wide as the picture
            return ops.transpose(ops.reshape(t, (-1, areas, height * width // areas, heads, half // heads)), (0, 1, 3, 2, 4))

        q, k, v = ops.split(conv_norm(3 * half)(x), 3, axis=-1)
        share = ops.softmax(ops.matmul(split(q), ops.transpose(split(k), (0, 1, 2, 4, 3))) / (half // heads) ** 0.5)
        found = ops.reshape(ops.transpose(ops.matmul(share, split(v)), (0, 1, 3, 2, 4)), (-1, height, width, half))
        place = layers.BatchNormalization()(layers.DepthwiseConv2D(7, padding="same", use_bias=False)(v))  # tells spots where they are
        return conv_norm(half)(found + place)

    def apply(x):
        parts = [conv_block(half)(x)]
        for _ in range(depth):
            x = parts[-1]
            for _ in range(2):
                x = layers.Add()([x, look(x)])
                x = layers.Add()([x, conv_norm(half)(conv_block(2 * half)(x))])
            parts.append(x)
        return conv_block(outputs)(layers.Concatenate()(parts))

    return apply`,
};
