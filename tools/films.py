"""Draws the films of the README. Every frame is calculated by the package, nothing is drawn after the results.

python tools/films.py            all of them
python tools/films.py banner     one
python tools/films.py --mp4 DIR  also as mp4, needs ffmpeg
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "style"))

import okna as o
from okna import Box
from ostre import Ostry, zapisz
from PIL import Image
from wykres import GRAY, NAVY, RED, plt

from mllabs import data, metrics, validation
from mllabs.cluster import kmeans, spread_start
from mllabs.linear import lasso
from mllabs.neighbours import Neighbours
from mllabs.network import Network
from mllabs.prepare import Standardise
from mllabs.svm import SVM
from mllabs.tree import Tree

ASSETS = HERE.parent / "docs" / "assets"
THREE = ["#c47622", "#008080", "#7a3b96"]
TINT = ["#f3dcc3", "#c4e4e2", "#dfcbe9"]
TEN = [
    "#1f4fd1", "#d02020", "#128a3e", "#c47622", "#7a3b96", "#0a8a94", "#c2187a", "#5a5a5a", "#8a6d00", "#1a1a6e",
]  # fmt: skip


def rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], float)


def picture(fig, w: int, h: int) -> Image.Image:
    """A matplotlib figure as a picture for a box of w x h units, twice as many pixels."""
    fig.set_size_inches(2 * w / 200, 2 * h / 200)
    fig.set_dpi(200)
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return im if im.size == (2 * w, 2 * h) else im.resize((2 * w, 2 * h), Image.LANCZOS)


def small(ax, title: str = "", x: str = "", y: str = "") -> None:
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel(x, fontsize=8)
    ax.set_ylabel(y, fontsize=8)
    ax.tick_params(labelsize=7, length=2)


def film(name: str, title: str, icon: str, frames, status, ms, h: int = 300, quality: int = 80) -> None:
    """One window with a figure per frame. frames: functions that draw into a new figure."""
    out = []
    for i, draw in enumerate(frames):
        s = Ostry(840, h)
        c = s.window(8, 8, 824, h - 16, title, icon, status=status(i))
        b = Box(c.x + 1, c.y + 1, c.w - 2, c.h - 2)
        fig = plt.figure()
        draw(fig)
        s.foto(b, picture(fig, b.w, b.h))
        out.append(s.gotowa())
    save(name, out, ms, quality)


def save(name: str, frames: list[np.ndarray], ms, quality: int) -> None:
    size = zapisz(frames, ASSETS / f"{name}.webp", ms, quality)
    print(f"{name}.webp: {len(frames)} frames, {size / 1e6:.2f} MB")
    if "--mp4" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--mp4") + 1])
        folder.mkdir(parents=True, exist_ok=True)
        each = [ms] * len(frames) if isinstance(ms, int) else ms
        fps, height, width = 25, *frames[0].shape[:2]
        command = f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {width}x{height} -r {fps} -i - -an -c:v libx264"
        command += f" -crf 18 -pix_fmt yuv420p -map_metadata -1 -movflags +faststart {folder / name}.mp4"
        with subprocess.Popen(command.split(), stdin=subprocess.PIPE) as p:
            for frame, t in zip(frames, each, strict=True):
                p.stdin.write(frame.tobytes() * max(1, round(t * fps / 1000)))


# banner -------------------------------------------------------------------------------------------------------------


def stamps(X: np.ndarray, y: np.ndarray, size: int) -> list[Image.Image]:
    """Every digit as a small picture with coloured ink on a transparent ground."""
    out = []
    for row, label in zip(X, y, strict=True):
        ink = Image.fromarray((np.clip(row.reshape(8, 8) * 1.25, 0, 1) * 255).astype(np.uint8))
        im = Image.new("RGBA", (size, size), (*rgb(TEN[label]).astype(int), 0))
        im.putalpha(ink.resize((size, size), Image.BICUBIC))
        out.append(im)
    return out


def banner() -> None:
    """A network with two neurons in its last hidden layer learns ten digits. The test pictures move on its map."""
    d, blocks = data.digits(), data.digit_blocks()
    train, test = np.flatnonzero(blocks < 10), np.flatnonzero(blocks >= 10)
    net = Network((64, 32, 2), epochs=60, rate=0.003, decay=1e-3, seed=4, map_layer=True)
    per_epoch = int(np.ceil(len(train) / net.batch))
    last = per_epoch * net.epochs
    wanted = np.unique(np.round(np.r_[0, np.geomspace(1, last, 110)]).astype(int))
    shots = []

    def watch(step, n):
        if step in wanted:
            out = n.layers(d.X[test])
            right = int(np.sum(out[-1].argmax(axis=1) == d.y[test]))
            shots.append((step, out[-2].copy(), n.W[-1].copy(), n.b[-1].copy(), right))

    net.fit(d.X[train], d.y[train], watch)
    w, h, size = 330, 196, 21
    marks = stamps(d.X[test], d.y[test], size)
    tints = np.array([255 - (255 - rgb(c)) * 0.24 for c in TEN])
    reach = np.array([np.quantile(np.abs(Z), 0.995, axis=0) * 1.16 for _, Z, *_ in shots])
    for i in range(1, len(reach)):  # the view follows slowly, so that the pictures move and not the axes
        reach[i] = 0.8 * reach[i - 1] + 0.2 * reach[i]
    frames, share = [], []
    for i, (step, Z, W, b, right) in enumerate(shots):
        rx, ry = reach[i]
        gx, gy = np.meshgrid(np.linspace(-rx, rx, 2 * w), np.linspace(ry, -ry, 2 * h))
        answer = (np.column_stack([gx.ravel(), gy.ravel()]) @ W + b).argmax(axis=1).reshape(2 * h, 2 * w)
        ground = Image.fromarray(tints[answer].astype(np.uint8))
        px = (Z[:, 0] / rx + 1) * w - size / 2
        py = (1 - Z[:, 1] / ry) * h - size / 2
        for mark, x, y in zip(marks, px, py, strict=True):
            ground.paste(mark, (round(x), round(y)), mark)
        share.append(right / len(test))
        epoch = step / per_epoch
        s = Ostry(840, 280)
        c = s.window(10, 10, 246, 236, "machine-learning-labs", "chart", status=["Lublin", "autumn 2026"])
        s.text(c.x + 10, c.y + 6, "Six labs,", "h1s", o.NAVY)
        s.text(c.x + 10, c.y + 38, "measured again", "h1s", o.NAVY, size=27)
        s.lines(
            c.x + 11,
            c.y + 78,
            ["Machine learning algorithms", "in numpy, and what is left of", "a lucky 45 of 45."],
            "lead",
            step=19,
        )
        for k, (icon, line) in enumerate(
            [("disk", "tested against scikit-learn"), ("question", "2000 splits instead of one")]
        ):
            s.icon(icon, c.x + 11, c.b - 46 + 21 * k, 16)
            s.text(c.x + 34, c.b - 44 + 21 * k, line, "ui")
        state = [f"epoch {epoch:4.1f} of {net.epochs}", f"{len(test)} test pictures, colour: the true digit"]
        c = s.window(262, 6, w + 12, h + 48, "network.exe, two neurons draw a map", "photos", status=state)
        s.foto(Box(c.x + 2, c.y + 1, w, h), ground)
        c = s.window(610, 24, 222, 216, "test.log", "scope", status=[f"{right} of {len(test)} right"])
        fig = plt.figure()
        ax = fig.add_subplot()
        t = [q[0] / per_epoch for q in shots[: i + 1]]
        ax.plot(t, np.array(share) * 100, color=NAVY, lw=1.6)
        ax.plot(t[-1:], [share[-1] * 100], "o", color=RED, ms=4)
        ax.set(
            xscale="symlog",
            xlim=(0, 70),
            ylim=(0, 100),
            xticks=[0, 1, 5, 20, 60],
            xticklabels=["0", "1", "5", "20", "60"],
        )
        small(ax, f"{share[-1] * 100:.0f}% right", "epoch")
        s.foto(Box(c.x + 1, c.y + 1, c.w - 2, c.h - 2), picture(fig, c.w - 2, c.h - 2))
        s.taskbar(
            [("chart", "machine-learning-labs"), ("photos", "network.exe"), ("scope", "test.log")],
            "26.12.2026",
            active=1,
        )
        frames.append(s.gotowa())
    save("banner", frames, [70] * (len(frames) - 1) + [3500], 76)


# one film for every lab ---------------------------------------------------------------------------------------------


def ground(ax, model, X, step: int = 220, scaler=None, colours=TINT) -> None:
    """Paints the answer of a model for every point of the axes."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    gx, gy = np.meshgrid(np.linspace(x0, x1, step), np.linspace(y0, y1, step))
    G = np.column_stack([gx.ravel(), gy.ravel()])
    answer = model.predict(scaler.transform(G) if scaler else G).reshape(step, step)
    im = np.array([rgb(c) for c in colours])[answer] / 255
    ax.imshow(im, extent=(x0, x1, y0, y1), origin="lower", aspect="auto", zorder=0, interpolation="bilinear")


def dots(ax, X, y, size: float = 13, **k) -> None:
    for c in np.unique(y):
        ax.scatter(*X[y == c].T, s=size, color=THREE[c], edgecolor="white", linewidth=0.4, zorder=3, **k)


def lab2() -> None:
    """The five neighbours of one bottle while the units of the two axes change from raw to standardised."""
    d = data.wine()
    X, y = d.X[:, [0, 12]], d.y
    spread = X.std(axis=0)
    one = 65
    rest = np.delete(np.arange(len(y)), one)
    blend = np.r_[np.zeros(8), 1 - np.linspace(1, 0, 34) ** 2, np.ones(16)]

    def frame(t):
        def draw(fig):
            weight = spread**-t  # t = 0: units as printed, t = 1: every column divided by its spread
            model = Neighbours(5).fit(X[rest] * weight, y[rest])
            distance = np.sqrt(np.sum(((X[rest] - X[one]) * weight) ** 2, axis=1))
            near = np.argsort(distance)[:5]
            a, b = fig.subplots(1, 2, width_ratios=[3, 2])
            a.set(xlim=(10.9, 15), ylim=(230, 1720))

            class Weighted:
                def predict(self, G):
                    return model.predict(G * weight)

            ground(a, Weighted(), X, 160)
            dots(a, X[rest], y[rest])
            for i in near:
                a.plot(*zip(X[one], X[rest[i]], strict=True), color="black", lw=0.9, zorder=2)
            angle = np.linspace(0, 2 * np.pi, 200)
            ring = X[one] + distance[near[-1]] * np.column_stack([np.cos(angle), np.sin(angle)]) / weight
            a.plot(*ring.T, color="black", lw=0.9, ls="--", zorder=4)
            a.plot(*X[one], "*", color=THREE[y[one]], mec="black", mew=0.7, ms=11, zorder=5)
            small(a, "How far the five nearest bottles reach", "alcohol, %", "proline, mg/l")
            share = (weight**2 * spread**2) / np.sum(weight**2 * spread**2) * 100
            b.barh(["proline", "alcohol"], share[::-1], color=[NAVY, "#c47622"])
            b.set_xlim(0, 100)
            for k, v in enumerate(share[::-1]):
                b.text(
                    min(v + 2, 78),
                    k,
                    f"{v:.2f}%" if v < 1 else f"{v:.0f}%",
                    va="center",
                    fontsize=9,
                    color="white" if v > 78 else "black",
                )
            small(b, "Share of each column in the squared distance", "%")

        return draw

    def status(i):
        t = blend[i]
        return [
            "wine, two of 13 columns",
            "raw units" if t == 0 else "divided by the spread" if t == 1 else "changing the units",
        ]

    film("lab2_scaling", "lab 2: why the columns are scaled", "chart", [frame(t) for t in blend], status, 90)


def lab3() -> None:
    """Polynomials of rising degree through 13 flowers, the other flowers in grey."""
    d = data.iris(petals=True)
    x, y = d.X.T
    a, b = validation.random_split(150, 137, np.random.default_rng(7))
    inside = b[(x[b] >= x[a].min()) & (x[b] <= x[a].max())]
    grid = np.linspace(x[a].min(), x[a].max(), 400)
    m, s = x[a].mean(), x[a].std()
    curves, r2, error = [], [], []
    for k in range(1, 9):
        p = np.polyfit((x[a] - m) / s, y[a], k)
        curves.append(np.polyval(p, (grid - m) / s))
        r2.append(metrics.r2(y[a], np.polyval(p, (x[a] - m) / s)))
        error.append(metrics.rmse(y[inside], np.polyval(p, (x[inside] - m) / s)))
    plan = [(k, t) for k in range(8) for t in ([1.0] * 7 if k == 0 else [*np.linspace(0.15, 1, 6), *[1.0] * 5])]

    def frame(k, t):
        def draw(fig):
            left, right = fig.subplots(1, 2, width_ratios=[3, 2])
            left.scatter(x[inside], y[inside], s=9, color="#b5b5b5", label=f"{len(inside)} other flowers")
            left.scatter(x[a], y[a], s=26, color=NAVY, zorder=4, label="13 flowers for the fit")
            curve = curves[k] if t == 1 else (1 - t) * curves[k - 1] + t * curves[k]
            left.plot(grid, curve, color=RED, lw=1.8, zorder=3)
            left.set(xlim=(0.8, 7), ylim=(-0.6, 3.2))
            left.legend(fontsize=7, loc="lower right")
            small(left, f"Polynomial of degree {k + 1}", "length of the petal, cm", "width, cm")
            n = np.arange(1, k + 2)
            right.plot(n, error[: k + 1], "o-", color=RED, ms=4, label="error on the others, cm")
            right.plot(n, 1 - np.array(r2[: k + 1]), "s-", color=NAVY, ms=4, label="1 - R2 on the 13")
            right.set(xlim=(0.5, 8.5), ylim=(0, max(0.5, min(1.5, max(error) * 1.1))), xticks=range(1, 9))
            right.legend(fontsize=7, loc="upper left")
            small(right, "The fit improves, the forecast does not", "degree")

        return draw

    def status(i):
        k = plan[i][0]
        return [f"R2 on the 13 flowers {r2[k]:.3f}", f"error on the others {error[k]:.2f} cm", "one draw of 1000"]

    film("lab3_degree", "lab 3: which degree of the polynomial", "chart", [frame(*p) for p in plan], status, 100)


def lab4() -> None:
    """Coefficients of the lasso while the penalty grows, with the error in cross validation."""
    d = data.diabetes()
    alphas = np.geomspace(0.05, 45, 56)
    Z = Standardise().fit(d.X).transform(d.X)
    paths = np.array([lasso(Z, d.y, a, tol=1e-6)[0] for a in alphas])
    folds = list(validation.random_folds(len(d.y), 10, np.random.default_rng(0)))
    error = np.zeros((len(alphas), 10))
    for j, (a, b) in enumerate(folds):
        s = Standardise().fit(d.X[a])
        A, B = s.transform(d.X[a]), s.transform(d.X[b])
        for i, alpha in enumerate(alphas):
            w, c = lasso(A, d.y[a], alpha, tol=1e-6)
            error[i, j] = metrics.rmse(d.y[b], B @ w + c)
    curve = error.mean(axis=1)

    def frame(i):
        def draw(fig):
            left, right = fig.subplots(1, 2, width_ratios=[3, 2])
            w = paths[i]
            left.barh(d.features, w, color=[GRAY if v == 0 else NAVY if v > 0 else RED for v in w])
            left.axvline(0, color="black", lw=0.8)
            left.invert_yaxis()
            left.set_xlim(-40, 40)
            small(left, "Weight of each measurement (standardised)", "change of the target for one standard deviation")
            right.plot(alphas, curve, color=GRAY, lw=1)
            right.plot(alphas[: i + 1], curve[: i + 1], color=NAVY)
            right.plot(alphas[i], curve[i], "o", color=RED, ms=5)
            right.set(xscale="log", ylim=(50, 80))
            small(right, "Error on patients left out", "penalty alpha")

        return draw

    film(
        "lab4_lasso",
        "lab 4: lasso, 442 patients with diabetes",
        "chart",
        [frame(i) for i in range(len(alphas))],
        lambda i: [
            f"alpha {alphas[i]:.2f}",
            f"{np.sum(paths[i] != 0)} of 10 columns in use",
            f"error {curve[i]:.1f} in 10 folds",
        ],
        [90] * (len(alphas) - 1) + [2000],
    )


def lab5() -> None:
    """A tree grows question by question: the areas on the left, the tree on the right."""
    d = data.iris(petals=True)
    folds = validation.repeated_folds(d.y, 5, 20)
    scores = validation.score_folds(Tree, d.X, d.y, folds)
    a, b = folds[int(np.flatnonzero(scores == np.median(scores))[0])]  # a usual fold, neither the best nor the worst
    X, y = d.X[a], d.y[a]
    tree = Tree().fit(X, y)
    inner = sorted((n for n in tree.nodes() if not n.leaf), key=lambda n: -n.gain * n.counts.sum())
    order, ready = [], [tree.root]
    while ready:  # the most useful question first, but never before its parent
        ready.sort(key=lambda n: -n.gain * n.counts.sum())
        node = ready.pop(0)
        order.append(node)
        ready += [c for c in (node.left, node.right) if not c.leaf]
    assert len(order) == len(inner)
    place, leaves = {}, iter(range(100))

    def put(node):
        if node.leaf:
            place[id(node)] = next(leaves)
        else:
            place[id(node)] = (put(node.left) + put(node.right)) / 2
        return place[id(node)]

    put(tree.root)

    def answer(P, asked):
        out = np.empty(len(P), int)
        for i, p in enumerate(P):
            node = tree.root
            while id(node) in asked:
                node = node.left if p[node.feature] <= node.threshold else node.right
            out[i] = node.counts.argmax()
        return out

    def frame(count, wipe):
        asked = {id(n) for n in order[:count]}

        def draw(fig):
            left, right = fig.subplots(1, 2, width_ratios=[1, 1])
            left.set(xlim=(0.7, 7.2), ylim=(0, 2.65))

            def areas(node, x0, x1, y0, y1):
                if id(node) not in asked:
                    left.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color=TINT[node.counts.argmax()], zorder=0, lw=0)
                    return
                t = node.threshold
                if node.feature == 0:
                    areas(node.left, x0, t, y0, y1)
                    areas(node.right, t, x1, y0, y1)
                    line = ([t, t], [y0, y0 + (y1 - y0) * (wipe if node is order[count - 1] else 1)])
                else:
                    areas(node.left, x0, x1, y0, t)
                    areas(node.right, x0, x1, t, y1)
                    line = ([x0, x0 + (x1 - x0) * (wipe if node is order[count - 1] else 1)], [t, t])
                left.plot(*line, color=RED if node is order[count - 1] else "black", lw=1.4, zorder=2)

            areas(tree.root, 0.7, 7.2, 0, 2.65)
            left.grid(False)
            dots(left, X, y)
            small(left, "120 flowers for training", "length of the petal, cm", "width of the petal, cm")
            right.axis("off")
            right.set(xlim=(-0.7, max(place.values()) + 0.7), ylim=(-max(n.depth for n in tree.nodes()) - 0.6, 0.6))

            def boxes(node):
                x, z = place[id(node)], -node.depth
                open_ = id(node) in asked
                if open_:
                    for child in (node.left, node.right):
                        right.plot([x, place[id(child)]], [z, z - 1], color="black", lw=0.8, zorder=1)
                        boxes(child)
                    text = f"{('length', 'width')[node.feature]}\n<= {node.threshold:.2f}"
                else:
                    text = "/".join(str(int(v)) for v in node.counts)
                new = count and node is order[count - 1]
                face = "white" if open_ else TINT[node.counts.argmax()]
                style = {"boxstyle": "square,pad=0.25", "fc": face, "ec": RED if new else "black", "lw": 1.0}
                right.text(x, z, text, ha="center", va="center", fontsize=6.6, bbox=style, zorder=3)

            boxes(tree.root)
            small(right, "The tree (setosa / versicolor / virginica)")

        return draw

    plan = [(0, 1.0)] * 6
    for n in range(1, len(order) + 1):
        plan += [(n, t) for t in (0.2, 0.4, 0.6, 0.8, *[1.0] * 7)]
    results = []
    for n in range(len(order) + 1):
        asked = {id(q) for q in order[:n]}
        results.append((int(np.sum(answer(X, asked) == y)), int(np.sum(answer(d.X[b], asked) == d.y[b]))))
    film(
        "lab5_tree",
        "lab 5: a decision tree grows",
        "tree",
        [frame(*p) for p in plan],
        lambda i: [
            f"{plan[i][0]} questions",
            f"training {results[plan[i][0]][0]} of 120",
            f"30 other flowers: {results[plan[i][0]][1]} right",
            f"full trees in 100 folds: {scores.mean() * 100:.1f}% on average",
        ],
        [100] * (len(plan) - 1) + [2500],
        h=330,
    )


def lab6() -> None:
    """Borders of k nearest neighbours with falling K and of an SVM with growing C on the same flowers."""
    d = data.iris(petals=True)
    scaler = Standardise().fit(d.X)
    Z = scaler.transform(d.X)
    ks = np.arange(41, 0, -1)
    cs = np.geomspace(0.02, 300, len(ks))

    def frame(i):
        def draw(fig):
            left, right = fig.subplots(1, 2, sharey=True)
            near = Neighbours(int(ks[i])).fit(Z, d.y)
            machine = SVM(cs[i]).fit(Z, d.y)
            for ax, model, title in (
                (left, near, f"nearest neighbours, K = {ks[i]}"),
                (right, machine, f"SVM rbf, C = {cs[i]:.3g}"),
            ):
                ax.set(xlim=(0.6, 7.2), ylim=(0, 2.65))
                ground(ax, model, Z, 180, scaler)
                ax.grid(False)
                dots(ax, d.X, d.y)
                small(ax, title, "length of the petal, cm", "width, cm" if ax is left else "")
            support = np.unique(np.concatenate([S for _, _, S, *_ in machine.machines]), axis=0)
            right.scatter(
                *scaler.inverse(support).T, s=30, facecolor="none", edgecolor="black", linewidth=0.7, zorder=4
            )

        return draw

    film(
        "lab6_borders",
        "lab 6: the border follows single flowers",
        "chart",
        [frame(i) for i in range(len(ks))],
        lambda i: ["all 150 flowers", "rings: support vectors", "left: fewer neighbours, right: larger C"],
        [130] * (len(ks) - 1) + [2500],
        h=330,
    )


def splits() -> None:
    """The split of the lab and then 2000 others, one by one: how many of 45 flowers five neighbours name."""
    from sklearn.model_selection import train_test_split

    from mllabs.experiments import LAB6

    d = data.iris(petals=True)
    rng = np.random.default_rng(0)
    model = LAB6["5 neighbours"]

    def right(a, b):
        return int(np.sum(model().fit(d.X[a], d.y[a]).predict(d.X[b]) == d.y[b]))

    a, b = train_test_split(np.arange(150), test_size=0.3, random_state=0)
    lab = right(a, b)
    draws = [validation.random_split(150, 45, rng) for _ in range(2000)]
    hits = np.array([right(*s) for s in draws])
    counts = np.unique(np.round(np.r_[np.zeros(9), np.arange(1, 16), np.geomspace(16, 2000, 50)]).astype(int))
    counts = np.r_[np.zeros(10, int), counts[1:]]

    def frame(n):
        tests = draws[n - 1][1] if n else b

        def draw(fig):
            left, axis = fig.subplots(1, 2, width_ratios=[2, 3])
            train = np.setdiff1d(np.arange(150), tests)
            left.scatter(*d.X[train].T, s=9, color="#b5b5b5")
            dots(left, d.X[tests], d.y[tests], 22)
            left.set(xlim=(0.6, 7.2), ylim=(0, 2.65))
            small(
                left,
                "The split of the lab" if n == 0 else f"Split {n}: 45 test flowers in colour",
                "length, cm",
                "width, cm",
            )
            bins = np.bincount(hits[:n], minlength=46)[36:46]
            axis.bar(range(36, 46), bins, color=[NAVY] * 9 + [RED], width=0.82)
            for x, v in zip(range(36, 46), bins, strict=True):
                if v:
                    axis.text(x, v, str(v), ha="center", va="bottom", fontsize=7)
            axis.set(xlim=(35.4, 45.6), ylim=(0, max(5, bins.max() * 1.18)), xticks=range(36, 46))
            axis.annotate("lab sheet", (45, 0), (45, axis.get_ylim()[1] * 0.9), ha="center", fontsize=8, color=RED,
                          arrowprops={"arrowstyle": "->", "color": RED, "lw": 1})  # fmt: skip
            small(axis, "Test flowers named correctly, of 45", "", "number of splits")

        return draw

    def status(i):
        n = counts[i]
        if n == 0:
            return ["5 nearest neighbours", f"lab: {lab} of 45, 100%"]
        return [
            "5 nearest neighbours",
            f"{n} splits",
            f"mean {hits[:n].mean() / 45 * 100:.1f}%",
            f"45 of 45 in {np.mean(hits[:n] == 45) * 100:.0f}% of them",
        ]

    film(
        "lab6_splits",
        "lab 6: one split was 100%, here are 2000",
        "chart",
        [frame(n) for n in counts],
        status,
        [130] * 10 + [260] * 8 + [110] * (len(counts) - 19) + [3500],
        h=320,
    )


def lab7() -> None:
    """Steps of k-means from a bad start and from a good one."""
    d = data.iris(petals=True)
    X = Standardise().fit(data.iris().X[:, :3]).transform(data.iris().X[:, :3])
    runs = [kmeans(X, spread_start(X, 3, np.random.default_rng(s))) for s in range(60)]
    good, bad = min(runs, key=lambda r: r.wcss), max(runs, key=lambda r: r.wcss)
    longest = max(len(good.path), len(bad.path))
    scaler = Standardise().fit(data.iris().X[:, :3])
    plan = [(k, t) for k in range(longest) for t in ([1.0] * 5 if k == 0 else [0.25, 0.5, 0.75, 1.0, 1.0])]
    flowers = data.iris().X
    del d

    def state(run, k, t):
        k = min(k, len(run.path) - 1)
        before = run.path[max(k - 1, 0)]
        centres = before + (run.path[k] - before) * t
        labels = ((X[:, None] - run.path[k][None]) ** 2).sum(-1).argmin(axis=1)
        return centres, labels, float(np.sum((X - run.path[k][labels]) ** 2))

    def frame(k, t):
        def draw(fig):
            for ax, run, name in zip(
                fig.subplots(1, 2, sharey=True), (good, bad), ("best of 60 starts", "worst of 60 starts"), strict=True
            ):
                centres, labels, wcss = state(run, k, t)
                order = np.argsort(np.argsort(run.centres[:, 2]))
                dots(ax, flowers[:, [0, 2]], order[labels], 14)
                cm = scaler.inverse(centres)
                for j in range(3):
                    trail = scaler.inverse(np.array([p[j] for p in run.path[: k + 1]]))
                    ax.plot(trail[:, 0], trail[:, 2], color="black", lw=0.8, zorder=4)
                    ax.plot(cm[j, 0], cm[j, 2], "X", ms=11, color=THREE[order[j]], mec="black", mew=1, zorder=5)
                ax.set(xlim=(4.1, 8.1), ylim=(0.7, 7.1))
                small(
                    ax,
                    f"{name}: sum of squares {wcss:.0f}",
                    "length of the sepal, cm",
                    "length of the petal, cm" if run is good else "",
                )

        return draw

    film(
        "lab7_kmeans",
        "lab 7: k-means looks for three groups",
        "chart",
        [frame(*p) for p in plan],
        lambda i: ["three columns, two of them shown", f"step {plan[i][0]}", "the species are not used"],
        [110] * (len(plan) - 1) + [2500],
        h=330,
    )


FILMS = {
    "banner": banner,
    "lab2": lab2,
    "lab3": lab3,
    "lab4": lab4,
    "lab5": lab5,
    "splits": splits,
    "lab6": lab6,
    "lab7": lab7,
}

if __name__ == "__main__":
    chosen = [a for a in sys.argv[1:] if a in FILMS] or list(FILMS)
    for name in chosen:
        FILMS[name]()
