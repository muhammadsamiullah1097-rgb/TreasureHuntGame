"""
Reinforcement Learning Lab 04  -  Alternative Solution
Game  : Treasure Hunt (grid world with walls, pits, a key and a locked chest)
Method: Q-Learning (off-policy TD control) with linearly decaying epsilon-greedy

Run:  python treasure_hunt_qlearning.py
"""
import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

OUT = os.path.dirname(os.path.abspath(__file__))

# GAME DEFINITION
#   S = start, # = wall, P = pit (deadly), K = key, T = treasure chest (needs key)
LAYOUT = [
    "S..#..",
    ".#...P",
    "...K#.",
    "#.P...",
    "...#P.",
    ".#...T",
]
ROWS, COLS = len(LAYOUT), len(LAYOUT[0])
ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}
NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}

R_STEP, R_BUMP, R_KEY, R_PIT, R_TREASURE = -1, -2, 30, -50, 100
MAX_STEPS = 80


def find(ch):
    for r in range(ROWS):
        for c in range(COLS):
            if LAYOUT[r][c] == ch:
                return (r, c)


START, KEY_POS, CHEST = find("S"), find("K"), find("T")
WALLS = {(r, c) for r in range(ROWS) for c in range(COLS) if LAYOUT[r][c] == "#"}
PITS = {(r, c) for r in range(ROWS) for c in range(COLS) if LAYOUT[r][c] == "P"}


class TreasureHunt:
    def reset(self):
        self.pos, self.has_key, self.t = START, 0, 0
        return (*self.pos, self.has_key)

    def step(self, a):
        dr, dc = ACTIONS[a]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        blocked = (not (0 <= nr < ROWS and 0 <= nc < COLS) or (nr, nc) in WALLS
                   or ((nr, nc) == CHEST and not self.has_key))
        reward, done, outcome = R_STEP, False, None
        if blocked:
            reward = R_BUMP
        else:
            self.pos = (nr, nc)
            if self.pos == KEY_POS and not self.has_key:
                self.has_key, reward = 1, reward + R_KEY
            if self.pos in PITS:
                reward, done, outcome = R_PIT, True, "fell_in_pit"
            elif self.pos == CHEST:
                reward, done, outcome = reward + R_TREASURE, True, "treasure"
        self.t += 1
        if not done and self.t >= MAX_STEPS:
            done, outcome = True, "timeout"
        return (*self.pos, self.has_key), reward, done, outcome


# Q-LEARNING AGENT
def pick(Q, s, eps, rng):
    if rng.random() < eps:
        return rng.randrange(4)
    q = Q[s]
    return rng.choice(np.flatnonzero(q == q.max()))


def run_episode(env, Q, eps, rng, learn=False, alpha=0.1, gamma=0.95):
    s = env.reset()
    a = pick(Q, s, eps, rng)
    total, steps, outcome, done = 0, 0, None, False
    while not done:
        s2, r, done, outcome = env.step(a)
        a2 = pick(Q, s2, eps, rng)
        if learn:
            target = r if done else r + gamma * Q[s2].max()      # Q-Learning target: best action in next state
            Q[s][a] += alpha * (target - Q[s][a])
        s, a = s2, a2
        total += r
        steps += 1
    return total, steps, outcome


def evaluate(Q, n=300, eps=0.0, seed=1):
    rng, env = random.Random(seed), TreasureHunt()
    res = [run_episode(env, Q, eps, rng) for _ in range(n)]
    return dict(success=np.mean([o == "treasure" for _, _, o in res]) * 100,
                pit=np.mean([o == "fell_in_pit" for _, _, o in res]) * 100,
                timeout=np.mean([o == "timeout" for _, _, o in res]) * 100,
                reward=np.mean([r for r, _, _ in res]),
                steps=np.mean([s for _, s, o in res if o == "treasure"] or [float("nan")]))


def train(episodes=6000, alpha=0.1, gamma=0.95, eps_hi=1.0, eps_lo=0.02, decay_frac=0.7, seed=2024):
    rng, env = random.Random(seed), TreasureHunt()
    Q = np.zeros((ROWS, COLS, 2, 4))
    log = dict(reward=[], steps=[], success=[], eps=[])
    for ep in range(episodes):
        eps = max(eps_lo, eps_hi - (eps_hi - eps_lo) * ep / (decay_frac * episodes))   # linear decay
        r, st, o = run_episode(env, Q, eps, rng, learn=True, alpha=alpha, gamma=gamma)
        log["reward"].append(r); log["steps"].append(st)
        log["success"].append(o == "treasure"); log["eps"].append(eps)
        if (ep + 1) % 1000 == 0:
            w = slice(-500, None)
            print(f"Episode {ep+1:5d} | eps={eps:.2f} | avg reward(last 500)={np.mean(log['reward'][w]):7.1f}"
                  f" | success={np.mean(log['success'][w])*100:5.1f}%")
    return Q, {k: np.array(v) for k, v in log.items()}


# ---------------------------------------------------------------------------
# PLOTS
# ---------------------------------------------------------------------------
def smooth(x, w=100):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_training(log):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    x = np.arange(99, len(log["reward"]))
    ax[0, 0].plot(log["reward"], alpha=.15, color="steelblue")
    ax[0, 0].plot(x, smooth(log["reward"]), color="crimson", lw=2)
    ax[0, 0].set(title="Total Reward per Episode (red = 100-episode average)", xlabel="Episode", ylabel="Reward")
    ax[0, 1].plot(x, smooth(log["success"].astype(float)) * 100, color="seagreen", lw=2)
    ax[0, 1].set(title="Success Rate (treasure reached)", xlabel="Episode", ylabel="% of episodes", ylim=(0, 105))
    ax[1, 0].plot(x, smooth(log["steps"]), color="darkorange", lw=2)
    ax[1, 0].set(title="Average Steps per Episode", xlabel="Episode", ylabel="Steps")
    ax[1, 1].plot(log["eps"], color="purple", lw=2)
    ax[1, 1].set(title="Exploration Rate (epsilon)", xlabel="Episode", ylabel="epsilon")
    for a in ax.flat:
        a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/qlearning_reward_graph.png", dpi=150); plt.close()


def draw_grid(ax, title):
    ax.set_xlim(-.5, COLS - .5); ax.set_ylim(ROWS - .5, -.5)
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS)); ax.set_title(title)
    ax.set_xticks(np.arange(-.5, COLS), minor=True); ax.set_yticks(np.arange(-.5, ROWS), minor=True)
    ax.grid(which="minor", color="gray", lw=.8); ax.tick_params(which="both", length=0)


def plot_policy(Q):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for k, ax in enumerate(axes):
        V = np.full((ROWS, COLS), np.nan)
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) not in WALLS:
                    V[r, c] = Q[r, c, k].max()
        im = ax.imshow(V, cmap="YlGn")
        draw_grid(ax, "Learned policy - " + ("WITHOUT key" if k == 0 else "WITH key"))
        for r in range(ROWS):
            for c in range(COLS):
                p = (r, c)
                if p in WALLS:
                    ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="black"))
                elif p in PITS:
                    ax.text(c, r, "PIT", ha="center", va="center", color="red", fontweight="bold")
                elif p == CHEST:
                    ax.text(c, r, "TREASURE", ha="center", va="center", color="goldenrod", fontweight="bold", fontsize=8)
                else:
                    tag = "K" if (p == KEY_POS and k == 0) else ("S" if p == START else "")
                    ax.text(c, r, ARROWS[int(np.argmax(Q[r, c, k]))], ha="center", va="center", fontsize=22)
                    if tag:
                        ax.text(c - .38, r - .3, tag, fontsize=11, fontweight="bold", color="navy")
        fig.colorbar(im, ax=ax, fraction=.046, label="max Q-value")
    plt.tight_layout(); plt.savefig(f"{OUT}/qlearning_policy_map.png", dpi=150); plt.close()


def greedy_path(Q):
    env = TreasureHunt(); s = env.reset(); path = [(START, 0)]; moves = []; total = 0; done = False
    while not done:
        a = int(np.argmax(Q[s])); s, r, done, o = env.step(a); total += r
        moves.append(NAMES[a]); path.append((env.pos, env.has_key))
    return path, moves, total, o


def plot_path(path):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    cmap = ListedColormap(["white"]); ax.imshow(np.zeros((ROWS, COLS)), cmap=cmap)
    draw_grid(ax, "Trained agent's route")
    for (r, c) in WALLS: ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="black"))
    for (r, c) in PITS: ax.text(c, r, "PIT", ha="center", va="center", color="red", fontweight="bold")
    ax.text(KEY_POS[1], KEY_POS[0], "KEY", ha="center", va="center", color="navy", fontweight="bold")
    ax.text(CHEST[1], CHEST[0], "TREASURE", ha="center", va="center", color="goldenrod", fontweight="bold", fontsize=8)
    ax.text(START[1], START[0], "START", ha="center", va="center", color="green", fontweight="bold", fontsize=8)
    ys = [p[0][0] for p in path]; xs = [p[0][1] for p in path]
    ax.plot(xs, ys, "o-", color="royalblue", lw=3, alpha=.8)
    plt.tight_layout(); plt.savefig(f"{OUT}/qlearning_demo_path.png", dpi=150); plt.close()


def ascii_frame(pos, has_key):
    rows = []
    for r in range(ROWS):
        line = ""
        for c in range(COLS):
            ch = LAYOUT[r][c]
            if (r, c) == pos: ch = "A"
            elif ch == "S": ch = "."
            elif ch == "K" and has_key: ch = "."
            line += ch + " "
        rows.append(line)
    return "\n".join(rows)


if __name__ == "__main__":
    random.seed(0); np.random.seed(0)
    print("Map:\n" + "\n".join(LAYOUT) + "\n")

    baseline = evaluate(np.zeros((ROWS, COLS, 2, 4)), eps=1.0)          # purely random agent
    print("Training Q-Learning agent ...\n")
    Q, log = train()
    final = evaluate(Q)

    print("\n=========== RESULTS (300 test episodes) ===========")
    print(f"Random agent : success={baseline['success']:5.1f}%  pit={baseline['pit']:5.1f}%  "
          f"timeout={baseline['timeout']:5.1f}%  avg reward={baseline['reward']:7.1f}")
    print(f"Q-Learning agent  : success={final['success']:5.1f}%  pit={final['pit']:5.1f}%  "
          f"timeout={final['timeout']:5.1f}%  avg reward={final['reward']:7.1f}  avg steps={final['steps']:.1f}")

    plot_training(log); plot_policy(Q)
    path, moves, total, outcome = greedy_path(Q); plot_path(path)

    lines = [f"Trained agent route ({len(moves)} moves): " + " -> ".join(moves),
             f"Total reward = {total}, outcome = {outcome}\n"]
    for i, (pos, k) in enumerate(path):
        lines.append(f"Step {i}  (key={'yes' if k else 'no'})\n{ascii_frame(pos, k)}\n")
    demo = "\n".join(lines)
    print("\n" + demo.split("\n\n")[0])
    open(f"{OUT}/qlearning_demo_game.txt", "w").write(demo)
