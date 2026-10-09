/** Python for "Play a game": the game itself, and deep Q-learning in both frameworks. */

type Framework = "pytorch" | "keras";

export const GAME_SIZE = 12;

export const gameCode = (framework: Framework) => `
SIZE = ${GAME_SIZE}  # rows and columns of the screen


class Catch:
    """Many games at once. A ball falls, drifts and bounces off the walls. Be under it when it lands."""

    def __init__(self, games, seed=0):
        self.games = games
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Start a new ball in every game and return the first screens."""
        self.row = 0
        self.ball = self.before = self.rng.integers(0, SIZE, self.games)
        self.drift = self.rng.integers(-1, 2, self.games)
        self.paddle = self.rng.integers(1, SIZE - 1, self.games)
        return self.screens()

    def screens(self):
        """Three layers per screen: the ball, where it was a moment ago, and the paddle."""
        x = np.zeros((self.games, 3, SIZE, SIZE), dtype="float32")
        game = np.arange(self.games)
        x[game, 0, self.row, self.ball] = 1
        x[game, 1, max(self.row - 1, 0), self.before] = 1
        for part in (-1, 0, 1):
            x[game, 2, -1, self.paddle + part] = 1
        return x${framework === "keras" ? ".transpose(0, 2, 3, 1)" : ""}

    def step(self, moves):
        """Make one move in every game. Returns the new screens, the rewards and whether the balls landed."""
        self.paddle = np.clip(self.paddle + moves - 1, 1, SIZE - 2)
        ahead = self.ball + self.drift
        self.drift = np.where((ahead < 0) | (ahead >= SIZE), -self.drift, self.drift)
        self.before, self.ball = self.ball, self.ball + self.drift
        self.row += 1
        landed = self.row == SIZE - 1
        caught = np.abs(self.ball - self.paddle) <= 1
        rewards = np.where(caught, 1, -1) if landed else np.zeros(self.games)
        return self.screens(), rewards.astype("float32"), landed

    def draw(self):
        """The first game as rows of text: o is the ball, === is the paddle."""
        rows = [["."] * SIZE for _ in range(SIZE)]
        paddle = self.paddle[0]
        rows[-1][paddle - 1 : paddle + 2] = "==="
        rows[self.row][self.ball[0]] = "o"
        return ["".join(row) for row in rows]`;

/** Settings that only a game needs. */
export const GAME_SETTINGS = `
GAMES = 32  # games played side by side
STEPS = 200  # moves per epoch in each game, with one lesson after every move
REFRESH = 100  # moves between updates of the target network
MEMORY = 20000  # how many past moves it can learn from
LOOK_AHEAD = 0.95  # what a reward one move later is worth now`;

const SHARED = `
def average_reward(choose, games=500):
    """Drop one ball in many new games. 1 means every ball was caught, -1 means none."""
    game = Catch(games, seed=1)
    screens, landed = game.screens(), False
    while not landed:
        screens, rewards, landed = game.step(choose(screens))
    return float(rewards.mean())


def show_game(model):
    """Play one game and print it, four moments side by side."""
    game = Catch(1, seed=2)
    screens, landed, moments = game.screens(), False, [game.draw()]
    while not landed:
        screens, rewards, landed = game.step(best_moves(model, screens))
        moments.append(game.draw())
    for i in range(0, len(moments), 4):
        print("\\n" + "\\n".join("   ".join(rows) for rows in zip(*moments[i : i + 4])))
    print("\\nCaught it!" if rewards[0] > 0 else "\\nMissed it.")`;

const TORCH_LEARN = `
def best_moves(model, screens):
    """The move with the highest score in every game."""
    model.eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(screens).to(next(model.parameters()).device))
    return scores.argmax(dim=1).cpu().numpy()


def learn(model, target, optimizer, batch):
    """One lesson: a move is worth its reward plus the best that can follow, judged by the target network."""
    device = next(model.parameters()).device
    screens, moves, rewards, after, landed = (torch.from_numpy(part).to(device) for part in batch)
    with torch.no_grad():
        worth = rewards + LOOK_AHEAD * target(after).amax(dim=1) * ~landed
    model.train()
    guess = model(screens).gather(1, moves[:, None]).squeeze(1)
    loss = nn.functional.huber_loss(guess, worth)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()`;

const KERAS_LEARN = `
def best_moves(model, screens):
    """The move with the highest score in every game."""
    return model.predict_on_batch(screens).argmax(axis=1)


def move_loss(answer, scores):
    """Huber loss on the score of the move that was made. The other moves are left alone."""
    made = ops.one_hot(ops.cast(answer[:, 0], "int32"), len(MOVES))
    guess = ops.sum(made * scores, axis=1, keepdims=True)
    return keras.losses.huber(answer[:, 1:], guess)


def learn(model, target, batch):
    """One lesson: a move is worth its reward plus the best that can follow, judged by the target network."""
    screens, moves, rewards, after, landed = batch
    worth = rewards + LOOK_AHEAD * target.predict_on_batch(after).max(axis=1) * ~landed
    return float(model.train_on_batch(screens, np.stack([moves, worth], axis=1).astype("float32")))`;

/** Everything after the network. `optimizer` is the expression that makes the chosen optimizer. */
export function playTraining(framework: Framework, optimizer: string): string {
  const torch = framework === "pytorch";
  const setup = torch
    ? `device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Network().to(device)
    target = Network().to(device).eval()  # an older copy, so the goal does not move with every lesson
    optimizer = ${optimizer}`
    : `model = build_network()
    model.summary()
    model.compile(optimizer=${optimizer}, loss=move_loss)
    target = build_network()  # an older copy, so the goal does not move with every lesson`;
  return `${(torch ? TORCH_LEARN : KERAS_LEARN).trim()}

${SHARED}


def main():
    ${setup}
    rng = np.random.default_rng(0)
    memory = deque(maxlen=MEMORY)
    luck = average_reward(lambda screens: rng.integers(len(MOVES), size=len(screens)))
    print(f"random moves  average reward {luck:+.2f}")

    game = Catch(GAMES)
    screens, total = game.screens(), EPOCHS * STEPS
    for step in range(total):
        if step % REFRESH == 0:
            ${torch ? "target.load_state_dict(model.state_dict())" : "target.set_weights(model.get_weights())"}
        explore = max(0.05, 1 - 2 * step / total)  # try random moves often at first, rarely later
        moves = np.where(rng.random(GAMES) < explore, rng.integers(len(MOVES), size=GAMES), best_moves(model, screens))
        after, rewards, landed = game.step(moves)
        memory.extend(zip(screens, moves, rewards, after, [landed] * GAMES))
        screens = game.reset() if landed else after

        batch = [memory[i] for i in rng.integers(len(memory), size=BATCH_SIZE)]
        loss = learn(model, target, ${torch ? "optimizer, " : ""}[np.array(part) for part in zip(*batch)])
        if (step + 1) % STEPS == 0:
            reward = average_reward(lambda screens: best_moves(model, screens))
            print(f"epoch {(step + 1) // STEPS}/{EPOCHS}  loss {loss:.4f}  average reward {reward:+.2f}  (random {luck:+.2f})")${torch ? "" : "\n            model.reset_metrics()"}

    ${torch ? 'torch.save(model.state_dict(), "model.pt")' : 'model.save("model.keras")'}
    show_game(model)
    return model`;
}
