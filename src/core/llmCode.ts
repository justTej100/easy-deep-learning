/** Python for the language model parts in llm.ts. Kept apart so the landing page does not have to download it. */

export const LLM_TORCH: Record<string, string> = {
  causal: `
class CausalAttention(nn.Module):
    """Every step looks back at all earlier steps, as in GPT-2."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        found = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  rotate: `
def rotate(x):
    """Turn each pair of numbers by an angle that depends on the step (RoPE)."""
    steps, size = x.shape[-2:]
    speed = 10000.0 ** (-torch.arange(0, size, 2, device=x.device) / size)
    angle = torch.arange(steps, device=x.device)[:, None] * speed
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1).flatten(-2)`,
  rotary: `
class RotaryAttention(nn.Module):
    """Causal attention with rotary positions, where several heads share one key and value."""

    def __init__(self, width, heads, groups, rotary, gate, window=0, level=False, after=False, dense=nn.Linear, before=True, exclusive=False, partial=False):
        super().__init__()
        size = width // heads
        self.heads, self.groups, self.rotary, self.window, self.exclusive, self.partial = heads, groups, rotary, window, exclusive, partial
        self.norm = nn.RMSNorm(width, eps=1e-6) if before else nn.Identity()
        self.query = dense(width, width, bias=False)
        self.history = dense(width, 2 * groups * size, bias=False)
        self.out = dense(width, width, bias=False)
        self.gate = nn.Linear(width, width, bias=False) if gate else None
        self.level = nn.ModuleList([nn.RMSNorm(size, eps=1e-6), nn.RMSNorm(size, eps=1e-6)]) if gate or level else None
        self.after = nn.RMSNorm(width, eps=1e-6) if after else nn.Identity()

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        q = self.query(x).view(batch, steps, self.heads, -1).transpose(1, 2)
        k, v = (t.view(batch, steps, self.groups, -1).transpose(1, 2) for t in self.history(x).chunk(2, dim=-1))
        if self.level is not None:
            q, k = self.level[0](q), self.level[1](k)
        if self.rotary and self.partial:  # only half of each vector marks the position
            q, k = (torch.cat([rotate(a), b], dim=-1) for a, b in (q.chunk(2, dim=-1), k.chunk(2, dim=-1)))
        elif self.rotary:
            q, k = rotate(q), rotate(k)
        k, v = (t.repeat_interleave(self.heads // self.groups, dim=1) for t in (k, v))
        near = None
        if self.window:  # only the last few steps, never a later one
            near = torch.ones(steps, steps, dtype=torch.bool, device=x.device).tril().triu(1 - self.window)
        found = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=near, is_causal=near is None)
        if self.exclusive:  # take out what the step already said itself
            own = nn.functional.normalize(v, dim=-1)
            found = found - (found * own).sum(dim=-1, keepdim=True) * own
        found = found.transpose(1, 2).reshape(batch, steps, width)
        return self.after(self.out(found if self.gate is None else found * self.gate(x).sigmoid()))`,
  bits: `
class BitDense(nn.Linear):
    """A dense layer whose weights act as -1, 0 or 1 times one shared size (BitNet b1.58).

    Exact weights are kept for training: the rounding happens on the way forward
    and is ignored on the way back.
    """

    def forward(self, x):
        x = nn.functional.rms_norm(x, (x.shape[-1],), eps=1e-6)
        scale = 127 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x = x + ((x * scale).round() / scale - x).detach()  # 8-bit inputs
        size = self.weight.abs().mean().clamp(min=1e-5)
        weight = self.weight + ((self.weight / size).round().clamp(-1, 1) * size - self.weight).detach()
        return nn.functional.linear(x, weight, self.bias)`,
  retention: `
class Retention(nn.Module):
    """Attention where older steps fade by a fixed amount instead of competing, as in RetNet."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.gate, self.out = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        place = torch.arange(steps, device=x.device)
        keep = 1 - 2.0 ** (-5 - torch.arange(self.heads, device=x.device))  # each head forgets at its own speed
        fade = (keep[:, None, None] ** (place[:, None] - place).clamp(min=0)).tril()
        found = (rotate(q) @ rotate(k).transpose(-1, -2) / q.shape[-1] ** 0.5 * fade) @ v
        found = nn.functional.layer_norm(found, (found.shape[-1],))  # every head and step on its own
        return self.out(found.transpose(1, 2).reshape(batch, steps, width) * nn.functional.silu(self.gate(x)))`,
  differential: `
class DifferentialAttention(nn.Module):
    """Look back twice and subtract, so that what both looks share cancels out."""

    def __init__(self, width, heads, depth):
        super().__init__()
        self.heads, size = heads, width // (2 * heads)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.start = 0.8 - 0.6 * 2.71828 ** (-0.3 * depth)  # how much is subtracted at first
        self.balance = nn.Parameter(torch.randn(4, size) * 0.1)
        self.level = nn.RMSNorm(2 * size, eps=1e-6)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q, k = (rotate(t.view(batch, steps, 2 * self.heads, -1).transpose(1, 2)) for t in (q, k))
        v = v.view(batch, steps, self.heads, -1).transpose(1, 2)
        later = torch.ones(steps, steps, dtype=torch.bool, device=x.device).triu(1)
        scores = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).masked_fill(later, float("-inf"))
        first, second = scores.softmax(dim=-1).view(batch, self.heads, 2, steps, steps).unbind(dim=2)
        a, b, c, d = self.balance
        found = self.level((first - ((a @ b).exp() - (c @ d).exp() + self.start) * second) @ v) * (1 - self.start)
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  recurrence: `
class GatedRecurrence(nn.Module):
    """One running average per channel, each with its own forget speed: the recurrent block of Griffin."""

    def __init__(self, width, blocks):
        super().__init__()
        size = width // blocks
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.pass_on, self.up, self.out = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.recent = nn.Conv1d(width, width, 4, padding=3, groups=width)
        self.gates = nn.Parameter(torch.randn(2, blocks, size, size) * size**-0.5)
        self.lean = nn.Parameter(torch.zeros(2, 1, 1, blocks, size))
        keep = torch.empty(width).uniform_(0.9**2, 0.999**2)  # start by remembering most of it
        self.speed = nn.Parameter(torch.log(keep**-0.5 - 1))

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        share = nn.functional.gelu(self.pass_on(x), approximate="tanh")
        x = self.recent(self.up(x).transpose(1, 2))[..., :steps].transpose(1, 2)
        gates = torch.einsum("btgi,ngij->nbtgj", x.reshape(batch, steps, *self.gates.shape[1:3]), self.gates) + self.lean
        admit, fade = gates.sigmoid().flatten(-2)
        fade = -8 * fade * nn.functional.softplus(self.speed)  # log of how much to keep
        size = (1e-6 - torch.expm1(2 * fade)).sqrt()  # keeps the average from growing
        size = torch.cat([torch.ones_like(size[:, :1]), size[:, 1:]], dim=1)
        return self.out(run_state(fade.exp(), size * admit * x) * share)`,
  matrix_lstm: `
class MatrixLSTM(nn.Module):
    """An LSTM with a table for a memory, computed for all steps at once: the mLSTM block of xLSTM."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, wide = heads, 2 * width
        self.norm = nn.LayerNorm(width, bias=False)
        self.up, self.down = nn.Linear(width, 2 * wide, bias=False), nn.Linear(wide, width, bias=False)
        self.recent = nn.Conv1d(wide, wide, 4, padding=3, groups=wide)
        self.qkv = nn.Parameter(torch.randn(3, wide // 4, 4, 4) * 0.3)  # tiny dense layers on groups of four
        self.write, self.keep = nn.Linear(3 * wide, heads), nn.Linear(3 * wide, heads)
        self.level, self.skip = nn.Parameter(torch.ones(wide)), nn.Parameter(torch.ones(wide))
        for gate in (self.write, self.keep):
            nn.init.zeros_(gate.weight)
        nn.init.normal_(self.write.bias, std=0.1)
        with torch.no_grad():
            self.keep.bias.copy_(torch.linspace(3, 6, heads))  # start by remembering nearly everything

    def forward(self, x):
        batch, steps, _ = x.shape

        def split(t):
            return t.view(batch, steps, self.heads, -1).transpose(1, 2)

        x, gate = self.up(self.norm(x)).chunk(2, dim=-1)
        recent = nn.functional.silu(self.recent(x.transpose(1, 2))[..., :steps].transpose(1, 2))
        four = torch.stack([recent, recent, x]).view(3, batch, steps, -1, 4)
        q, k, v = torch.einsum("nbtgi,ngij->nbtgj", four, self.qkv).flatten(-2)
        every = torch.cat([q, k, v], dim=-1)
        write, keep = split(self.write(every)), split(nn.functional.logsigmoid(self.keep(every))).cumsum(dim=2)

        # How much of what was written at one step is left at a later one, as a log so it cannot overflow.
        later = torch.ones(steps, steps, dtype=torch.bool, device=x.device).triu(1)
        left = (keep - keep.transpose(-1, -2) + write.transpose(-1, -2)).masked_fill(later, float("-inf"))
        most = left.amax(dim=-1, keepdim=True).detach()
        q, k, v = split(q), split(k), split(v)
        match = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 * (left - most).exp()
        found = match @ v / torch.maximum(match.sum(dim=-1, keepdim=True).abs(), (-most).exp())
        found = nn.functional.layer_norm(found, (found.shape[-1],)).transpose(1, 2).reshape(batch, steps, -1)
        return self.down((self.level * found + self.skip * recent) * nn.functional.silu(gate))`,
  running: `
def run_state(keep, add):
    """Go through the steps in order: fade the state, add to it, and note it down."""
    state, seen = torch.zeros_like(add[:, 0]), []
    for fade, new in zip(keep.unbind(1), add.unbind(1)):
        state = fade * state + new
        seen.append(state)
    return torch.stack(seen, dim=1)`,
  mamba: `
class SelectiveState(nn.Module):
    """A running state that decides what to write and how fast to forget."""

    def __init__(self, wide, state, rank):
        super().__init__()
        self.sizes = [rank, state, state]
        self.recent = nn.Conv1d(wide, wide, 4, padding=3, groups=wide)
        self.choose = nn.Linear(wide, rank + 2 * state, bias=False)
        self.pace = nn.Linear(rank, wide)
        with torch.no_grad():  # start with step sizes between 0.001 and 0.1
            start = 10 ** (torch.rand(wide) * 2 - 3)
            self.pace.bias.copy_(torch.log(torch.expm1(start)))
        self.fade = nn.Parameter(torch.arange(1.0, state + 1).log().repeat(wide, 1))
        self.direct = nn.Parameter(torch.ones(wide))

    def forward(self, x):
        x = nn.functional.silu(self.recent(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2))
        pace, write, read = self.choose(x).split(self.sizes, dim=-1)
        pace = nn.functional.softplus(self.pace(pace)).unsqueeze(-1)
        memory = run_state(torch.exp(-pace * self.fade.exp()), pace * write.unsqueeze(2) * x.unsqueeze(-1))
        return (memory * read.unsqueeze(2)).sum(dim=-1) + self.direct * x


class Mamba(nn.Module):
    """Widen, run the state over the steps, and gate the result. Can also read from the end to the start."""

    def __init__(self, width, expand, state, both=False):
        super().__init__()
        wide = width * expand
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.up, self.down = nn.Linear(width, 2 * wide, bias=False), nn.Linear(wide, width, bias=False)
        self.states = nn.ModuleList(SelectiveState(wide, state, -(-width // 16)) for _ in range(2 if both else 1))

    def forward(self, x):
        x, gate = self.up(self.norm(x)).chunk(2, dim=-1)
        found = self.states[0](x)
        if len(self.states) == 2:
            found = (found + self.states[1](x.flip(1)).flip(1)) / 2
        return self.down(found * nn.functional.silu(gate))`,
  mamba2: `
class Mamba2(nn.Module):
    """Mamba with one fading speed per head, worked out for all steps at once like attention."""

    def __init__(self, width, heads, state, expand):
        super().__init__()
        wide = width * expand
        self.heads, self.state, self.wide = heads, state, wide
        self.norm, self.level = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(wide, eps=1e-6)
        self.up, self.down = nn.Linear(width, 2 * wide + 2 * state + heads, bias=False), nn.Linear(wide, width, bias=False)
        self.recent = nn.Conv1d(wide + 2 * state, wide + 2 * state, 4, padding=3, groups=wide + 2 * state)
        start = 10 ** (torch.rand(heads) * 2 - 3)  # step sizes between 0.001 and 0.1
        self.pace = nn.Parameter(torch.log(torch.expm1(start)))
        self.fade = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        self.direct = nn.Parameter(torch.ones(heads, 1, 1))

    def forward(self, x):
        batch, steps, _ = x.shape
        gate, x, pace = self.up(self.norm(x)).split([self.wide, self.wide + 2 * self.state, self.heads], dim=-1)
        x = nn.functional.silu(self.recent(x.transpose(1, 2))[..., :steps].transpose(1, 2))
        x, write, read = x.split([self.wide, self.state, self.state], dim=-1)
        x = x.reshape(batch, steps, self.heads, -1).transpose(1, 2)
        pace = nn.functional.softplus(pace + self.pace).transpose(1, 2)
        faded = (pace * self.fade.exp()[:, None]).cumsum(dim=-1)
        faded = (faded.unsqueeze(-1) - faded.unsqueeze(-2)).clamp(min=0)  # how much fades between any two steps
        match = ((read @ write.transpose(1, 2)).unsqueeze(1) * torch.exp(-faded)).tril()
        found = match @ (x * pace.unsqueeze(-1)) + self.direct * x
        found = found.transpose(1, 2).reshape(batch, steps, self.wide)
        return self.down(self.level(found * nn.functional.silu(gate)))`,
  previous: `
def previous(x):
    """Every step moved one place later, so each one sees the step before it."""
    return nn.functional.pad(x, (0, 0, 1, 0))[:, :-1]`,
  time_mix: `
class TimeMix(nn.Module):
    """A table of facts that is faded, corrected and read at every step, as in RWKV-7."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, small = heads, max(4, width // 8)
        self.norm, self.level = nn.LayerNorm(width), nn.GroupNorm(heads, width, eps=64e-5)
        self.blend = nn.Parameter(torch.full((6, width), 0.5))  # how much of the previous step goes into each part
        self.ask, self.key, self.value, self.out = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.small = nn.ModuleList(nn.Linear(width, small, bias=False) for _ in range(3))
        self.large = nn.ModuleList(nn.Linear(small, width, bias=False) for _ in range(3))
        self.fade = nn.Parameter(torch.linspace(-6.5, -1.5, width))  # start with some channels that hardly forget
        self.fix = nn.Parameter(torch.zeros(width))
        self.erase, self.boost = nn.Parameter(torch.full((width,), 0.85)), nn.Parameter(torch.ones(width))
        self.now = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        ask, key, value, fade, fix, gate = x + (previous(x) - x) * self.blend[:, None, None]
        r, k, v = self.ask(ask), self.key(key), self.value(value)
        fade = torch.exp(-0.6065 * torch.sigmoid(self.fade + self.large[0](torch.tanh(self.small[0](fade)))))
        fix = torch.sigmoid(self.fix + self.large[1](self.small[1](fix)))
        gate = self.large[2](torch.sigmoid(self.small[2](gate)))

        def split(t):
            return t.view(batch, steps, self.heads, -1)

        old = nn.functional.normalize(split(k * self.erase), dim=-1)
        k = k * (1 + (fix - 1) * self.boost)
        memory, found = x.new_zeros(batch, self.heads, width // self.heads, width // self.heads), []
        for keep, wipe, spot, add, new, look in zip(*(t.unbind(1) for t in (split(fade), old * split(fix), old, split(v), split(k), split(r)))):
            said = memory @ spot.unsqueeze(-1)  # what the table says for this key
            memory = memory * keep.unsqueeze(-2) - said * wipe.unsqueeze(-2) + add.unsqueeze(-1) * new.unsqueeze(-2)
            found.append((memory @ look.unsqueeze(-1)).squeeze(-1))
        found = self.level(torch.stack(found, dim=1).reshape(-1, width)).view(batch, steps, width)
        now = split(r * k * self.now).sum(dim=-1, keepdim=True) * split(v)
        return self.out(gate * (found + now.reshape(batch, steps, width)))`,
  channel_mix: `
class ChannelMix(nn.Module):
    """Blend with the previous step, widen, square, narrow, as in RWKV."""

    def __init__(self, width, inner):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.blend = nn.Parameter(torch.full((width,), 0.5))
        self.up, self.down = nn.Linear(width, inner, bias=False), nn.Linear(inner, width, bias=False)

    def forward(self, x):
        x = self.norm(x)
        return self.down(torch.relu(self.up(x + (previous(x) - x) * self.blend)).square())`,
  memory: `
class MemoryAttention(nn.Module):
    """Attention that reads from a fixed-size memory instead of the whole history.

    "linear" adds every fact, "delta" replaces the old fact, "gated" also fades
    the memory, and "kimi" fades every channel at its own speed. Steps are handled
    in chunks: exact attention inside a chunk, the memory for everything before it.
    With several writes, every step corrects more than one fact (DeltaProduct).
    """

    def __init__(self, width, heads, rule, chunk=16, writes=1):
        super().__init__()
        self.heads, self.rule, self.chunk, self.writes = heads, rule, chunk, writes
        wide = (1 + 2 * writes) * width
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, wide, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        if rule != "linear":
            self.write = nn.Linear(width, heads * writes)
        if rule in ("gated", "kimi"):
            self.keep = nn.Linear(width, heads if rule == "gated" else width)
            nn.init.constant_(self.keep.bias, 4.0)  # start by remembering nearly everything
            self.recent = nn.Conv1d(wide, wide, 4, padding=3, groups=wide, bias=False)  # a glance at the last few steps
            self.level = nn.RMSNorm(width // heads, eps=1e-6)
            self.gate = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, steps, width = x.shape

        def split(t, times=1):
            return t.reshape(batch, steps * times, self.heads, -1).transpose(1, 2)

        x = self.norm(x)
        qkv = self.qkv(x)
        if self.rule in ("gated", "kimi"):
            qkv = self.recent(qkv.transpose(1, 2))[..., :steps].transpose(1, 2)
        q, k, v = qkv.split([width, self.writes * width, self.writes * width], dim=-1)
        q, k, v = split(q), split(k, self.writes), split(v, self.writes)
        write = fade = None
        if self.rule == "linear":
            q, k = nn.functional.elu(q) + 1, nn.functional.elu(k) + 1
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)  # an extra column of ones counts what was added
        else:
            q, k = (nn.functional.normalize(nn.functional.silu(t), dim=-1) for t in (q, k))
            write = split(self.write(x).sigmoid(), self.writes)  # how strongly to write each fact
        if self.rule in ("gated", "kimi"):
            fade = split(nn.functional.logsigmoid(self.keep(x)).clamp(min=-3))  # log of how much to keep
        if self.writes > 1:  # treat the facts of a step as small steps; read after the last one
            write, q = 2 * write, q.repeat_interleave(self.writes, dim=2)  # up to 2 can also turn a fact around
            if fade is not None:  # fade only once per step
                fade = torch.stack([fade] + [torch.zeros_like(fade)] * (self.writes - 1), dim=3).flatten(2, 3)

        memory = q.new_zeros(batch, self.heads, q.shape[-1], v.shape[-1])
        answers = []
        for start in range(0, q.shape[2], self.chunk):
            now = slice(start, start + self.chunk)
            ask, look, store, new = q[:, :, now], k[:, :, now], k[:, :, now], v[:, :, now]
            if fade is not None:
                faded = fade[:, :, now].cumsum(dim=2)
                ask, look, store = ask * faded.exp(), look * faded.exp(), store * (-faded).exp()
            if write is not None:  # keep only what the memory did not already say, solved for the whole chunk at once
                strength = write[:, :, now]
                clash = torch.tril(strength * (look @ store.transpose(-1, -2)), -1)
                new = torch.linalg.solve_triangular(
                    clash + torch.eye(clash.shape[-1], device=x.device), strength * (new - look @ memory), upper=False, unitriangular=True
                )
            answers.append(ask @ memory + torch.tril(ask @ store.transpose(-1, -2)) @ new)
            memory = memory + store.transpose(-1, -2) @ new
            if fade is not None:
                memory = memory * faded[:, :, -1:].transpose(-1, -2).exp()
        found = torch.cat(answers, dim=2)[:, :, self.writes - 1 :: self.writes]
        if self.rule == "linear":
            found = found[..., :-1] / (found[..., -1:] + 1e-6)  # turn the sum into an average
        if fade is not None:
            found = self.level(found) * split(self.gate(x).sigmoid())
        return self.out(found.transpose(1, 2).reshape(batch, steps, width))`,
  latent: `
class LatentAttention(nn.Module):
    """Looks back at every step, but stores each one as a few numbers (multi-head latent attention)."""

    def __init__(self, width, heads, latent, gate):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Sequential(nn.Linear(width, latent, bias=False), nn.Linear(latent, width, bias=False))
        self.store = nn.Linear(width, latent, bias=False)  # all that has to be remembered per step
        self.expand = nn.Linear(latent, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, width, bias=False) if gate else None

    def forward(self, x):
        batch, steps, width = x.shape
        x = self.norm(x)
        k, v = self.expand(self.store(x)).chunk(2, dim=-1)
        q, k, v = (t.view(batch, steps, self.heads, -1).transpose(1, 2) for t in (self.query(x), k, v))
        found = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        found = found.transpose(1, 2).reshape(batch, steps, width)
        return self.out(found if self.gate is None else found * self.gate(x).sigmoid())`,
  bend: `
def bend(x, style):
    """GELU, or a gated unit where one half decides how much of the other half passes."""
    if style == "gelu":
        return nn.functional.gelu(x)
    gate, value = x.chunk(2, dim=-1)
    if style == "swiglu":
        return nn.functional.silu(gate) * value
    if style == "geglu":
        return nn.functional.gelu(gate, approximate="tanh") * value
    return 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(value / 25)  # SiTU: both halves level off`,
  feed_forward: `
class FeedForward(nn.Module):
    """Widen, bend, narrow."""

    def __init__(self, width, inner, style, after=False, dense=nn.Linear, before=True):
        super().__init__()
        plain = style == "gelu"
        self.style = style
        self.norm = nn.Identity() if not before else nn.LayerNorm(width) if plain else nn.RMSNorm(width, eps=1e-6)
        self.up = dense(width, inner if plain else 2 * inner, bias=plain)
        self.down = dense(inner, width, bias=plain)
        self.after = nn.RMSNorm(width, eps=1e-6) if after else nn.Identity()

    def forward(self, x):
        return self.after(self.down(bend(self.up(self.norm(x)), self.style)))`,
  experts: `
class MixtureOfExperts(nn.Module):
    """A router picks a few small networks for each step; a shared expert can help on all of them.

    At this size it is simplest to run every expert and zero the ones not picked.
    Large models skip them, which is where the speed comes from.
    """

    def __init__(self, width, experts, active, latent, inner, style, shared=True):
        super().__init__()
        self.active, self.style = active, style
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.router = nn.Linear(width, experts, bias=False)
        size = latent or width  # 0 means the experts work at full width
        self.squeeze = nn.Linear(width, latent, bias=False) if latent else nn.Identity()
        self.up = nn.Parameter(torch.randn(experts, size, 2 * inner) * size**-0.5)
        self.down = nn.Parameter(torch.randn(experts, inner, size) * inner**-0.5)
        self.expand = nn.Sequential(nn.RMSNorm(latent, eps=1e-6), nn.Linear(latent, width, bias=False)) if latent else nn.Identity()
        self.shared = nn.ModuleList([nn.Linear(width, 2 * inner, bias=False), nn.Linear(inner, width, bias=False)]) if shared else None

    def forward(self, x):
        x = self.norm(x)
        scores = self.router(x)
        lowest = scores.topk(self.active, dim=-1).values[..., -1:]
        share = scores.masked_fill(scores < lowest, float("-inf")).softmax(dim=-1)
        inside = bend(torch.einsum("btl,elf->btef", self.squeeze(x), self.up), self.style)
        picked = self.expand(torch.einsum("btef,efl,bte->btl", inside, self.down, share))
        return picked if self.shared is None else picked + self.shared[1](bend(self.shared[0](x), self.style))`,
  depth: `
class AttentionResidual(nn.Module):
    """Blend earlier results; a learned query decides how much of each to use."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.query = nn.Parameter(torch.zeros(width))  # starts as a plain average

    def forward(self, *earlier):
        earlier = torch.stack(earlier, dim=2)
        share = (self.norm(earlier) @ self.query).softmax(dim=2)
        return (earlier * share.unsqueeze(-1)).sum(dim=2)`,
};

export const LLM_KERAS: Record<string, string> = {
  learned_position: `
@keras.saving.register_keras_serializable()
class LearnedPosition(layers.Layer):
    """Adds a learned vector to each step."""

    def build(self, shape):
        self.place = self.add_weight(shape=shape[1:], initializer=keras.initializers.RandomNormal(stddev=0.02))

    def call(self, x):
        return x + self.place`,
  causal: `
def causal_attention(width, heads):
    """Every step looks back at all earlier steps, as in GPT-2."""

    def apply(x):
        x = layers.LayerNormalization(epsilon=1e-5)(x)
        return layers.MultiHeadAttention(heads, key_dim=width // heads)(x, x, use_causal_mask=True)

    return apply`,
  rotate: `
def rotate(x):
    """Turn each pair of numbers by an angle that depends on the step (RoPE)."""
    heads, steps, size = x.shape[1:]
    angle = np.arange(steps)[:, None] * 10000.0 ** (-np.arange(0, size, 2) / size)
    cos, sin = np.cos(angle).astype("float32"), np.sin(angle).astype("float32")
    a, b = x[..., 0::2], x[..., 1::2]
    return ops.reshape(ops.stack([a * cos - b * sin, a * sin + b * cos], axis=-1), (-1, heads, steps, size))`,
  rotary: `
def rotary_attention(width, heads, groups, rotary, gate, window=0, level=False, after=False, dense=layers.Dense, before=True, exclusive=False, partial=False):
    """Causal attention with rotary positions, where several heads share one key and value."""
    size = width // heads

    def apply(x):
        steps = x.shape[1]

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, size)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x) if before else x
        q = split(dense(width, use_bias=False)(x), heads)
        k, v = (split(t, groups) for t in ops.split(dense(2 * groups * size, use_bias=False)(x), 2, axis=-1))
        if gate or level:
            q, k = layers.RMSNormalization(epsilon=1e-6)(q), layers.RMSNormalization(epsilon=1e-6)(k)
        if rotary and partial:  # only half of each vector marks the position
            q, k = (ops.concatenate([rotate(t[..., : size // 2]), t[..., size // 2 :]], axis=-1) for t in (q, k))
        elif rotary:
            q, k = rotate(q), rotate(k)
        k, v = ops.repeat(k, heads // groups, axis=1), ops.repeat(v, heads // groups, axis=1)
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        if window:  # and those too far back
            scores = scores - 1e9 * ops.tril(ops.ones((steps, steps)), k=-window)
        found = ops.matmul(ops.softmax(scores), v)
        if exclusive:  # take out what the step already said itself
            own = ops.normalize(v, axis=-1)
            found = found - ops.sum(found * own, axis=-1, keepdims=True) * own
        found = ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width))
        if gate:
            found = found * layers.Dense(width, activation="sigmoid", use_bias=False)(x)
        found = dense(width, use_bias=False)(found)
        return layers.RMSNormalization(epsilon=1e-6)(found) if after else found

    return apply`,
  running: `
def run_state(keep, add):
    """The state after every step, when each step fades the old state and adds to it.

    Worked out in a few doubling passes instead of one step at a time: first over
    pairs, then groups of 4, 8, 16 and so on.
    """
    steps, reach = add.shape[1], 1

    def later(t):
        return ops.pad(t[:, :-reach], ((0, 0), (reach, 0)) + ((0, 0),) * (len(t.shape) - 2))

    while reach < steps:  # each pass doubles how far back every step can see
        add = add + keep * later(add)
        keep = keep * later(keep)
        reach *= 2
    return add`,
  bits: `
@keras.saving.register_keras_serializable()
class BitDense(layers.Dense):
    """A dense layer whose weights act as -1, 0 or 1 times one shared size (BitNet b1.58).

    Exact weights are kept for training: the rounding happens on the way forward
    and is ignored on the way back.
    """

    def call(self, x):
        x = x / ops.sqrt(ops.mean(ops.square(x), axis=-1, keepdims=True) + 1e-6)
        scale = 127 / ops.maximum(ops.max(ops.abs(x), axis=-1, keepdims=True), 1e-5)
        x = x + ops.stop_gradient(ops.round(x * scale) / scale - x)  # 8-bit inputs
        weight = ops.convert_to_tensor(self.kernel)
        size = ops.maximum(ops.mean(ops.abs(weight)), 1e-5)
        weight = weight + ops.stop_gradient(ops.clip(ops.round(weight / size), -1, 1) * size - weight)
        x = ops.matmul(x, weight)
        return x + self.bias if self.use_bias else x`,
  retention: `
def retention(width, heads):
    """Attention where older steps fade by a fixed amount instead of competing, as in RetNet."""

    def apply(x):
        steps = x.shape[1]

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q, k, v = map(split, ops.split(layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1))
        age = np.arange(steps)[:, None] - np.arange(steps)
        keep = 1 - 2.0 ** (-5 - np.arange(heads))  # each head forgets at its own speed
        fade = np.tril(keep[:, None, None] ** np.maximum(age, 0)).astype("float32")
        found = ops.matmul(ops.matmul(rotate(q), ops.transpose(rotate(k), (0, 1, 3, 2))) / (width // heads) ** 0.5 * fade, v)
        found = layers.LayerNormalization(epsilon=1e-5, center=False, scale=False)(found)  # every head and step on its own
        found = ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width))
        return layers.Dense(width, use_bias=False)(found * layers.Dense(width, activation="silu", use_bias=False)(x))

    return apply`,
  differential: `
@keras.saving.register_keras_serializable()
class Subtract(layers.Layer):
    """Subtract a learned share of the second look from the first."""

    def __init__(self, start, **kwargs):
        super().__init__(**kwargs)
        self.start = start

    def build(self, shape):
        self.balance = self.add_weight(shape=(4, shape[-1]), initializer=keras.initializers.RandomNormal(stddev=0.1))

    def call(self, q, first, second):  # q is only here for its size
        a, b, c, d = (self.balance[i] for i in range(4))
        return first - (ops.exp(ops.sum(a * b)) - ops.exp(ops.sum(c * d)) + self.start) * second


def differential_attention(width, heads, depth):
    """Look back twice and subtract, so that what both looks share cancels out."""
    size = width // (2 * heads)
    start = 0.8 - 0.6 * 2.71828 ** (-0.3 * depth)  # how much is subtracted at first

    def apply(x):
        steps = x.shape[1]

        def split(t, count):
            return ops.transpose(ops.reshape(t, (-1, steps, count, width // count)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q, k, v = ops.split(layers.Dense(3 * width, use_bias=False)(x), 3, axis=-1)
        q, k, v = rotate(split(q, 2 * heads)), rotate(split(k, 2 * heads)), split(v, heads)
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / size**0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        looks = ops.reshape(ops.softmax(scores), (-1, heads, 2, steps, steps))
        found = ops.matmul(Subtract(start)(q, looks[:, :, 0], looks[:, :, 1]), v)
        found = layers.RMSNormalization(epsilon=1e-6)(found) * (1 - start)
        return layers.Dense(width, use_bias=False)(ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width)))

    return apply`,
  recurrence: `
@keras.saving.register_keras_serializable()
class RunningAverage(layers.Layer):
    """One running average per channel, each with its own forget speed."""

    def build(self, shape):
        keep = np.random.uniform(0.9**2, 0.999**2, shape[-1])  # start by remembering most of it
        self.speed = self.add_weight(shape=(shape[-1],), initializer="zeros")
        self.speed.assign(np.log(keep**-0.5 - 1))

    def call(self, x, fade):
        fade = -8 * fade * ops.softplus(self.speed)  # log of how much to keep
        size = ops.sqrt(1e-6 - ops.expm1(2 * fade))  # keeps the average from growing
        size = ops.concatenate([ops.ones_like(size[:, :1]), size[:, 1:]], axis=1)
        return run_state(ops.exp(fade), size * x)


def gated_recurrence(width, blocks):
    """The recurrent block of Griffin: a glance back, a running average and a gate."""

    def apply(x):
        steps, size = x.shape[1], width // blocks
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        share = ops.gelu(layers.Dense(width)(x), approximate=True)
        x = layers.DepthwiseConv1D(4)(layers.ZeroPadding1D((3, 0))(layers.Dense(width)(x)))

        def gate():
            grouped = ops.reshape(x, (-1, steps, blocks, size))
            dense = layers.EinsumDense("btgi,gij->btgj", output_shape=(steps, blocks, size), bias_axes="gj", activation="sigmoid")
            return ops.reshape(dense(grouped), (-1, steps, width))

        return layers.Dense(width)(RunningAverage()(gate() * x, gate()) * share)

    return apply`,
  matrix_lstm: `
def matrix_lstm(width, heads):
    """An LSTM with a table for a memory, computed for all steps at once: the mLSTM block of xLSTM."""
    wide = 2 * width

    def turn(t):
        return ops.transpose(t, (0, 1, 3, 2))

    def apply(x):
        steps = x.shape[1]

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, steps, heads, t.shape[-1] // heads)), (0, 2, 1, 3))

        def by_four(t):  # tiny dense layers on groups of four
            dense = layers.EinsumDense("btgi,gij->btgj", output_shape=(steps, wide // 4, 4), kernel_initializer=keras.initializers.RandomNormal(stddev=0.3))
            return ops.reshape(dense(ops.reshape(t, (-1, steps, wide // 4, 4))), (-1, steps, wide))

        def volume(t):  # one learned number per channel
            return layers.EinsumDense("bti,i->bti", output_shape=(steps, wide), kernel_initializer="ones")(t)

        x = layers.LayerNormalization(epsilon=1e-5, center=False)(x)
        x, gate = ops.split(layers.Dense(2 * wide, use_bias=False)(x), 2, axis=-1)
        recent = layers.DepthwiseConv1D(4, activation="silu")(layers.ZeroPadding1D((3, 0))(x))
        q, k, v = by_four(recent), by_four(recent), by_four(x)
        every = ops.concatenate([q, k, v], axis=-1)
        write = split(layers.Dense(heads, kernel_initializer="zeros", bias_initializer=keras.initializers.RandomNormal(stddev=0.1))(every))
        keep = layers.Dense(heads, kernel_initializer="zeros")(every) + np.linspace(3, 6, heads, dtype="float32")  # remembers nearly everything at first
        keep = ops.cumsum(split(ops.log_sigmoid(keep)), axis=2)

        # How much of what was written at one step is left at a later one, as a log so it cannot overflow.
        left = keep - turn(keep) + turn(write) - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)
        most = ops.stop_gradient(ops.max(left, axis=-1, keepdims=True))
        q, k, v = split(q), split(k), split(v)
        match = ops.matmul(q, turn(k)) / (wide // heads) ** 0.5 * ops.exp(left - most)
        found = ops.matmul(match, v) / ops.maximum(ops.abs(ops.sum(match, axis=-1, keepdims=True)), ops.exp(-most))
        found = layers.LayerNormalization(epsilon=1e-5, center=False, scale=False)(found)
        found = ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, wide))
        return layers.Dense(width, use_bias=False)((volume(found) + volume(recent)) * ops.silu(gate))

    return apply`,
  mamba: `
@keras.saving.register_keras_serializable()
class SelectiveState(layers.Layer):
    """A running state that decides what to write and how fast to forget."""

    def __init__(self, state, rank, **kwargs):
        super().__init__(**kwargs)
        self.state, self.rank = state, rank

    def build(self, shape):
        wide = shape[-1]
        start = 10 ** (np.random.rand(wide) * 2 - 3)  # step sizes between 0.001 and 0.1
        self.choose = layers.Dense(self.rank + 2 * self.state, use_bias=False)
        self.choose.build((None, wide))
        self.pace = layers.Dense(wide)
        self.pace.build((None, self.rank))
        self.pace.bias.assign(np.log(np.expm1(start)))
        self.fade = self.add_weight(shape=(wide, self.state), initializer="zeros")
        self.fade.assign(np.tile(np.log(np.arange(1, self.state + 1)), (wide, 1)))
        self.direct = self.add_weight(shape=(wide,), initializer="ones")

    def call(self, x):
        pace, write, read = ops.split(self.choose(x), [self.rank, self.rank + self.state], axis=-1)
        pace = ops.expand_dims(ops.softplus(self.pace(pace)), -1)
        keep = ops.exp(-pace * ops.exp(self.fade))
        memory = run_state(keep, pace * ops.expand_dims(write, 2) * ops.expand_dims(x, -1))
        return ops.sum(memory * ops.expand_dims(read, 2), axis=-1) + self.direct * x


def mamba(width, expand, state, both=False):
    """Widen, look at the last few steps, run the state, and gate the result. Can also read backwards."""

    def scan(x):
        x = layers.DepthwiseConv1D(4, activation="silu")(layers.ZeroPadding1D((3, 0))(x))
        return SelectiveState(state, -(-width // 16))(x)

    def apply(x):
        x = layers.Dense(2 * width * expand, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x))
        x, gate = ops.split(x, 2, axis=-1)
        found = scan(x)
        if both:
            found = (found + ops.flip(scan(ops.flip(x, axis=1)), axis=1)) / 2
        return layers.Dense(width, use_bias=False)(found * ops.silu(gate))

    return apply`,
  mamba2: `
@keras.saving.register_keras_serializable()
class HeadState(layers.Layer):
    """A running state with one fading speed per head, worked out for all steps at once like attention."""

    def __init__(self, heads, **kwargs):
        super().__init__(**kwargs)
        self.heads = heads

    def build(self, *shapes):
        start = 10 ** (np.random.rand(self.heads) * 2 - 3)  # step sizes between 0.001 and 0.1
        self.pace = self.add_weight(shape=(self.heads,), initializer="zeros")
        self.pace.assign(np.log(np.expm1(start)))
        self.fade = self.add_weight(shape=(self.heads, 1), initializer=keras.initializers.RandomUniform(0, 2.7))
        self.direct = self.add_weight(shape=(self.heads, 1, 1), initializer="ones")

    def call(self, x, pace, write, read):
        steps, wide = x.shape[1:]
        x = ops.transpose(ops.reshape(x, (-1, steps, self.heads, wide // self.heads)), (0, 2, 1, 3))
        pace = ops.transpose(ops.softplus(pace + self.pace), (0, 2, 1))
        faded = ops.cumsum(pace * ops.exp(self.fade), axis=-1)
        faded = ops.maximum(ops.expand_dims(faded, -1) - ops.expand_dims(faded, -2), 0)  # how much fades between any two steps
        match = ops.expand_dims(ops.matmul(read, ops.transpose(write, (0, 2, 1))), 1)
        match = ops.tril(match * ops.exp(-faded))  # nothing from later steps
        found = ops.matmul(match, x * ops.expand_dims(pace, -1)) + self.direct * x
        return ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, wide))


def mamba2(width, heads, state, expand):
    """Widen, look at the last few steps, run the state, and gate the result."""
    wide = width * expand

    def apply(x):
        x = layers.Dense(2 * wide + 2 * state + heads, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(x))
        gate, x, pace = ops.split(x, [wide, 2 * wide + 2 * state], axis=-1)
        x = layers.DepthwiseConv1D(4, activation="silu")(layers.ZeroPadding1D((3, 0))(x))
        x, write, read = ops.split(x, [wide, wide + state], axis=-1)
        found = HeadState(heads)(x, pace, write, read)
        return layers.Dense(width, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(found * ops.silu(gate)))

    return apply`,
  previous: `
def previous(x):
    """Every step moved one place later, so each one sees the step before it."""
    return ops.pad(x, ((0, 0), (1, 0), (0, 0)))[:, :-1]`,
  time_mix: `
@keras.saving.register_keras_serializable()
class TimeMix(layers.Layer):
    """A table of facts that is faded, corrected and read at every step, as in RWKV-7."""

    def __init__(self, heads, **kwargs):
        super().__init__(**kwargs)
        self.heads = heads

    def build(self, shape):
        width = shape[-1]
        small = max(4, width // 8)

        def number(start, *size):
            return self.add_weight(shape=(*size, width), initializer=keras.initializers.Constant(start))

        self.blend = number(0.5, 6)  # how much of the previous step goes into each part
        self.dense = [self.add_weight(shape=(width, width), initializer="glorot_uniform") for _ in range(4)]
        self.small = [self.add_weight(shape=(width, small), initializer="glorot_uniform") for _ in range(3)]
        self.large = [self.add_weight(shape=(small, width), initializer="glorot_uniform") for _ in range(3)]
        self.fade, self.fix, self.erase, self.boost = number(0.0), number(0.0), number(0.85), number(1.0)
        self.fade.assign(np.linspace(-6.5, -1.5, width))  # start with some channels that hardly forget
        self.now, self.level, self.lean = number(0.0), number(1.0), number(0.0)

    def call(self, x):
        steps, width = x.shape[1:]
        before = previous(x) - x
        ask, key, value, fade, fix, gate = (x + before * self.blend[i] for i in range(6))
        r, k, v = (ops.matmul(t, w) for t, w in zip((ask, key, value), self.dense))
        fade = ops.matmul(ops.tanh(ops.matmul(fade, self.small[0])), self.large[0])
        fade = ops.exp(-0.6065 * ops.sigmoid(self.fade + fade))
        fix = ops.sigmoid(self.fix + ops.matmul(ops.matmul(fix, self.small[1]), self.large[1]))
        gate = ops.matmul(ops.sigmoid(ops.matmul(gate, self.small[2])), self.large[2])

        def split(t):
            return ops.reshape(t, (-1, steps, self.heads, width // self.heads))

        old = split(k * self.erase)
        old = old / ops.sqrt(ops.sum(ops.square(old), axis=-1, keepdims=True) + 1e-12)
        k = k * (1 + (fix - 1) * self.boost)

        parts = (split(fade), old * split(fix), old, split(v), split(k), split(r))
        memory, found = ops.zeros_like(parts[3][:, 0, :, :, None] * parts[4][:, 0, :, None, :]), []
        for keep, wipe, spot, add, new, look in zip(*(ops.unstack(t, steps, axis=1) for t in parts)):
            said = ops.matmul(memory, spot[..., None])  # what the table says for this key
            memory = memory * keep[..., None, :] - said * wipe[..., None, :] + add[..., None] * new[..., None, :]
            found.append(ops.matmul(memory, look[..., None])[..., 0])
        found = ops.stack(found, axis=1)
        middle, spread = ops.mean(found, axis=-1, keepdims=True), ops.var(found, axis=-1, keepdims=True)
        found = ops.reshape((found - middle) / ops.sqrt(spread + 64e-5), (-1, steps, width)) * self.level + self.lean
        now = ops.sum(split(r * k * self.now), axis=-1, keepdims=True) * split(v)
        return ops.matmul(gate * (found + ops.reshape(now, (-1, steps, width))), self.dense[3])


def time_mix(width, heads):
    def apply(x):
        return TimeMix(heads)(layers.LayerNormalization(epsilon=1e-5)(x))

    return apply`,
  channel_mix: `
@keras.saving.register_keras_serializable()
class Blend(layers.Layer):
    """Blend each step with the one before it."""

    def build(self, shape):
        self.blend = self.add_weight(shape=(shape[-1],), initializer=keras.initializers.Constant(0.5))

    def call(self, x):
        return x + (previous(x) - x) * self.blend


def channel_mix(width, inner):
    """Blend with the previous step, widen, square, narrow, as in RWKV."""

    def apply(x):
        x = Blend()(layers.LayerNormalization(epsilon=1e-5)(x))
        return layers.Dense(width, use_bias=False)(ops.square(layers.Dense(inner, activation="relu", use_bias=False)(x)))

    return apply`,
  memory: `
def memory_attention(width, heads, rule, chunk=16, writes=1):
    """Attention that reads from a fixed-size memory instead of the whole history.

    "linear" adds every fact, "delta" replaces the old fact, "gated" also fades
    the memory, and "kimi" fades every channel at its own speed. Steps are handled
    in chunks: exact attention inside a chunk, the memory for everything before it.
    With several writes, every step corrects more than one fact (DeltaProduct).
    """

    def turn(t):
        return ops.transpose(t, (0, 1, 3, 2))

    def apply(x):
        steps = x.shape[1]

        def split(t, times=1):
            return ops.transpose(ops.reshape(t, (-1, steps * times, heads, t.shape[-1] // times // heads)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        qkv = layers.Dense((1 + 2 * writes) * width, use_bias=False)(x)
        if rule in ("gated", "kimi"):  # a glance at the last few steps
            qkv = layers.DepthwiseConv1D(4, use_bias=False)(layers.ZeroPadding1D((3, 0))(qkv))
        q, k, v = ops.split(qkv, [width, (1 + writes) * width], axis=-1)
        q, k, v = split(q), split(k, writes), split(v, writes)
        write = fade = memory = None
        if rule == "linear":
            q, k = ops.elu(q) + 1, ops.elu(k) + 1
            v = ops.concatenate([v, ops.ones_like(v[..., :1])], axis=-1)  # an extra column of ones counts what was added
        else:
            q, k = ops.normalize(ops.silu(q), axis=-1), ops.normalize(ops.silu(k), axis=-1)
            write = split(layers.Dense(heads * writes, activation="sigmoid")(x), writes)  # how strongly to write each fact
        if rule in ("gated", "kimi"):  # start by remembering nearly everything
            keep = layers.Dense(heads if rule == "gated" else width, bias_initializer=keras.initializers.Constant(4.0))(x)
            fade = split(ops.maximum(ops.log_sigmoid(keep), -3.0))  # log of how much to keep
        if writes > 1:  # treat the facts of a step as small steps; read after the last one
            write, q = 2 * write, ops.repeat(q, writes, axis=2)  # up to 2 can also turn a fact around
            if fade is not None:  # fade only once per step
                fade = ops.stack([fade] + [ops.zeros_like(fade)] * (writes - 1), axis=3)
                fade = ops.reshape(fade, (-1, heads, steps * writes, fade.shape[-1]))

        answers = []
        for start in range(0, steps * writes, chunk):
            stop = min(start + chunk, steps * writes)
            ask, look, new = q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop]
            store = look
            if fade is not None:
                faded = ops.cumsum(fade[:, :, start:stop], axis=2)
                ask, look, store = ask * ops.exp(faded), look * ops.exp(faded), store * ops.exp(-faded)
            if write is not None:  # keep only what the memory did not already say, solved for the whole chunk at once
                strength = write[:, :, start:stop]
                if memory is not None:
                    new = new - ops.matmul(look, memory)
                clash = ops.tril(strength * ops.matmul(look, turn(store)), k=-1)
                new = ops.solve_triangular(clash + ops.eye(stop - start), strength * new, lower=True)
            answer = ops.matmul(ops.tril(ops.matmul(ask, turn(store))), new)
            answers.append(answer if memory is None else answer + ops.matmul(ask, memory))
            added = ops.matmul(turn(store), new)
            memory = added if memory is None else memory + added
            if fade is not None:
                memory = memory * ops.exp(turn(faded[:, :, -1:]))
        found = ops.concatenate(answers, axis=2)[:, :, writes - 1 :: writes]
        if rule == "linear":
            found = found[..., :-1] / (found[..., -1:] + 1e-6)  # turn the sum into an average
        if fade is not None:
            gate = split(layers.Dense(width, activation="sigmoid", use_bias=False)(x))
            found = layers.RMSNormalization(epsilon=1e-6)(found) * gate
        found = ops.reshape(ops.transpose(found, (0, 2, 1, 3)), (-1, steps, width))
        return layers.Dense(width, use_bias=False)(found)

    return apply`,
  latent: `
def latent_attention(width, heads, latent, gate):
    """Looks back at every step, but stores each one as a few numbers (multi-head latent attention)."""

    def apply(x):
        steps = x.shape[1]

        def split(t):
            return ops.transpose(ops.reshape(t, (-1, steps, heads, width // heads)), (0, 2, 1, 3))

        x = layers.RMSNormalization(epsilon=1e-6)(x)
        q = layers.Dense(width, use_bias=False)(layers.Dense(latent, use_bias=False)(x))
        stored = layers.Dense(latent, use_bias=False)(x)  # all that has to be remembered per step
        k, v = ops.split(layers.Dense(2 * width, use_bias=False)(stored), 2, axis=-1)
        scores = ops.matmul(split(q), ops.transpose(split(k), (0, 1, 3, 2))) / (width // heads) ** 0.5
        scores = scores - 1e9 * ops.triu(ops.ones((steps, steps)), k=1)  # hide later steps
        found = ops.transpose(ops.matmul(ops.softmax(scores), split(v)), (0, 2, 1, 3))
        found = ops.reshape(found, (-1, steps, width))
        if gate:
            found = found * layers.Dense(width, activation="sigmoid", use_bias=False)(x)
        return layers.Dense(width, use_bias=False)(found)

    return apply`,
  bend: `
def bend(x, style):
    """GELU, or a gated unit where one half decides how much of the other half passes."""
    if style == "gelu":
        return ops.gelu(x, approximate=False)
    gate, value = ops.split(x, 2, axis=-1)
    if style == "swiglu":
        return ops.silu(gate) * value
    if style == "geglu":
        return ops.gelu(gate, approximate=True) * value
    return 4 * ops.tanh(gate / 4) * ops.sigmoid(gate) * 25 * ops.tanh(value / 25)  # SiTU: both halves level off`,
  feed_forward: `
def feed_forward(width, inner, style, after=False, dense=layers.Dense, before=True):
    """Widen, bend, narrow."""
    plain = style == "gelu"

    def apply(x):
        if before:
            x = layers.LayerNormalization(epsilon=1e-5)(x) if plain else layers.RMSNormalization(epsilon=1e-6)(x)
        x = bend(dense(inner if plain else 2 * inner, use_bias=plain)(x), style)
        x = dense(width, use_bias=plain)(x)
        return layers.RMSNormalization(epsilon=1e-6)(x) if after else x

    return apply`,
  experts: `
def mixture_of_experts(width, experts, active, latent, inner, style, shared=True):
    """A router picks a few small networks for each step; a shared expert can help on all of them.

    At this size it is simplest to run every expert and zero the ones not picked.
    Large models skip them, which is where the speed comes from.
    """

    def apply(x):
        steps = x.shape[1]
        x = layers.RMSNormalization(epsilon=1e-6)(x)
        scores = layers.Dense(experts, use_bias=False)(x)
        lowest = ops.top_k(scores, active)[0][..., -1:]
        share = ops.softmax(ops.where(scores < lowest, -1e9, scores))
        small = layers.Dense(latent, use_bias=False)(x) if latent else x  # 0 means the experts work at full width
        inside = layers.EinsumDense("btl,elf->btef", output_shape=(steps, experts, 2 * inner))(small)
        results = layers.EinsumDense("btef,efl->btel", output_shape=(steps, experts, latent or width))(bend(inside, style))
        picked = ops.sum(results * ops.expand_dims(share, -1), axis=2)
        if latent:
            picked = layers.Dense(width, use_bias=False)(layers.RMSNormalization(epsilon=1e-6)(picked))
        if shared:
            picked = picked + layers.Dense(width, use_bias=False)(bend(layers.Dense(2 * inner, use_bias=False)(x), style))
        return picked

    return apply`,
  depth: `
def attention_residual():
    """Blend earlier results; a learned query decides how much of each to use."""

    def apply(*earlier):
        earlier = ops.stack(earlier, axis=2)
        scores = layers.Dense(1, use_bias=False, kernel_initializer="zeros")(layers.RMSNormalization(epsilon=1e-6)(earlier))
        return ops.sum(earlier * ops.softmax(scores, axis=2), axis=2)

    return apply`,
};
