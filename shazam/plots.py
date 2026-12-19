
import matplotlib

matplotlib.use("Agg")       # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402

from . import config as C                # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _clean(ax, grid_axis="y"):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def class_names():
    return [C.DISPLAY[c] for c in C.CLASSES]


def _draw_confusion(ax, cm, title):

    cm = np.asarray(cm, dtype=float)
    names = class_names()
    row_sum = cm.sum(axis=1, keepdims=True)
    ratio = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)
    ax.imshow(ratio, cmap=SEQ, vmin=0, vmax=1)
    n = len(names)
    for i in range(n):
        for j in range(n):
            color = "white" if ratio[i, j] > 0.55 else INK
            ax.text(j, i - 0.10, f"{int(cm[i, j])}", ha="center", va="center", color=color,
                    fontsize=12, fontweight="bold")
            ax.text(j, i + 0.22, f"{ratio[i, j]:.0%}", ha="center", va="center", color=color, fontsize=8)
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)       # 칸 사이 흰 틈
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title)


def plot_confusion(cm, path, title="Confusion matrix", subtitle=""):

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    _draw_confusion(ax, cm, title + (f"\n{subtitle}" if subtitle else ""))
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_pair(cm_before, cm_after, path, title_before="Before", title_after="After"):

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3))
    _draw_confusion(axes[0], cm_before, title_before)
    _draw_confusion(axes[1], cm_after, title_after)
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curves(histories, path, title="Learning curves"):

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for ax, key, label in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        ends = []
        for name, color in (("train", BLUE), ("val", ORANGE)):
            col = f"{name}_{key}"
            runs = [[h[col] for h in hist] for hist in histories if hist and col in hist[0]]
            if not runs:
                continue
            arr = np.array(runs)
            x = np.arange(1, arr.shape[1] + 1)
            for r in arr:
                ax.plot(x, r, color=color, linewidth=0.6, alpha=0.18)
            mean = arr.mean(axis=0)
            ax.plot(x, mean, color=color, linewidth=2, label=name, solid_capstyle="round")
            ax.plot(x[-1], mean[-1], "o", color=color, markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5)
            ends.append((name, x[-1], mean[-1]))
        _clean(ax)
        ax.set_xlabel("Epoch")
        ax.set_title(label)
        if key == "acc":
            ax.set_ylim(0, 1.02)
        ax.margins(x=0.16)
        # 끝점 이름표: 두 선의 끝이 가까우면 위아래로 살짝 벌려 겹치지 않게 한다
        lo, hi = ax.get_ylim()
        close = len(ends) == 2 and abs(ends[0][2] - ends[1][2]) < 0.07 * (hi - lo)
        for name, xe, ye in ends:
            other = [e[2] for e in ends if e[0] != name]
            dy = 0 if not close else (7 if ye >= other[0] and name == max(ends, key=lambda e: e[2])[0] else -7)
            ax.annotate(f"{name} {ye:.2f}", (xe, ye), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=2)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_experiments(rows, path, title="Cross-validation accuracy by experiment", kept=None):

    names = [r["exp"] for r in rows]
    mean = np.array([r["val_acc"] for r in rows])
    std = np.array([r["val_acc_std"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    gray = "#b6bcc6"
    colors = [BLUE if (kept is None or n in kept) else gray for n in names]
    ax.barh(y, mean, height=0.42, color=colors, xerr=std,
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2.5})
    for yi, m, s_ in zip(y, mean, std):
        ax.text(m + s_ + 0.012, yi, f"{m:.1%}", va="center", fontsize=9, color=INK)
    chance = 1.0 / len(C.CLASSES)
    ax.axvline(chance, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(chance + 0.008, -0.95, f"chance {chance:.0%}", color=INK2, fontsize=8, va="center")
    ax.set_yticks(y, names)
    ax.set_ylim(-1.3, len(rows) - 0.4)
    top = max(0.6, float((mean + std).max()) + 0.12)
    ax.set_xlim(0, top)
    ticks = [t for t in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if t <= top]
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_xlabel("window accuracy on held-out videos (mean and std over seeds)")
    _clean(ax, grid_axis="x")
    if kept is not None:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=BLUE, label="kept (path to the final model)"),
                           Patch(color=gray, label="tried, not kept")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, fontsize=8.5)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def plot_matrix(values, row_names, col_names, path, title, fmt="{:.0%}", vmin=0.0, vmax=1.0,
                cmap=None, figsize=None):

    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=figsize or (1.3 * len(col_names) + 2.2, 0.42 * len(row_names) + 1.3))
    ax.imshow(values, cmap=cmap or SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    span = (vmax - vmin) or 1.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            color = "white" if (v - vmin) / span > 0.55 else INK
            ax.text(j, i, fmt.format(v), ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(col_names)), col_names)
    ax.set_yticks(range(len(row_names)), row_names)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(col_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_names), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, pad=14)
    fig.savefig(path)
    plt.close(fig)


def plot_threshold(rows, chosen, path, title="'Unknown' threshold: coverage vs accuracy"):

    tau = [r["tau"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for key, color, label in (("coverage", BLUE, "answered (coverage)"),
                              ("acc_answered", ORANGE, "accuracy when answered")):
        vals = [r[key] for r in rows]
        ax.plot(tau, vals, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.axvline(chosen, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(chosen + 0.015, 0.06, f"chosen tau = {chosen:.1f}", color=INK2, fontsize=8, ha="left")
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("threshold tau (max probability below tau -> UNKNOWN)")
    _clean(ax)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def plot_detection(table, path, title="Hand tracking success rate by class"):

    names = [C.DISPLAY[r["label"]] for r in table]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for off, key, color, label in ((-0.17, "lhand_rate", BLUE, "left hand"),
                                   (0.17, "rhand_rate", ORANGE, "right hand")):
        vals = [r[key] for r in table]
        ax.bar(x + off, vals, width=0.3, color=color, label=label)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    _clean(ax)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def plot_video_pairs(grids, path):

    labels = [c for c in grids if len(grids[c][0]) >= 2]
    ncol = 2 if len(labels) > 1 else 1
    nrow = int(np.ceil(len(labels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.9 * ncol, 3.9 * nrow + 0.5), squeeze=False)
    fill = {"same": "#cce3fd", "mirror": "#fbd3be", "-": "#f1f1f1"}
    for ax in axes.ravel()[len(labels):]:
        ax.axis("off")
    for ax, label in zip(axes.ravel(), labels):
        ids, grid = grids[label]
        n = len(ids)
        short = [v.split("_")[-1] for v in ids]
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                r = grid[a][b]
                if r is None:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="white"))
                    continue
                kind = r["result"]
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, color=fill[kind]))
                ax.text(j, i - 0.12, kind if kind != "-" else "-", ha="center", va="center",
                        fontsize=11, fontweight="bold", color=INK if kind != "-" else INK2)
                ax.text(j, i + 0.24, f"{min(r['same'], r['mirror']):.2f}", ha="center", va="center",
                        fontsize=9, color=INK2)
        ax.set_xticks(range(n), short, fontsize=11)
        ax.set_yticks(range(n), short, fontsize=11)
        ax.set_aspect("equal")
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{C.DISPLAY[label]} videos", fontsize=12)
    fig.suptitle("Do two videos of the same label show the same poses?\n"
                 "same = same direction,  mirror = left-right flipped,  - = no match   "
                 "(number = match score, lower = clearer)", x=0.02, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def plot_timeline(windows, path, title=""):

    names = class_names()
    ids = list(dict.fromkeys(w["video_id"] for w in windows))
    fig, axes = plt.subplots(len(ids), 1, figsize=(9.2, 1.55 * len(ids) + 0.6), squeeze=False)
    for ax, vid in zip(axes[:, 0], ids):
        rows = [w for w in windows if w["video_id"] == vid]
        true = C.CLASSES.index(rows[0]["true"])
        ax.axhspan(true - 0.42, true + 0.42, color="#eef4fd", zorder=0)
        ok = [(w["start_sec"] + 0.5, C.CLASSES.index(w["pred"])) for w in rows if w["pred"] == w["true"]]
        bad = [(w["start_sec"] + 0.5, C.CLASSES.index(w["pred"])) for w in rows if w["pred"] != w["true"]]
        if ok:
            ax.scatter(*zip(*ok), s=26, color=BLUE, marker="o", label="correct", zorder=3)
        if bad:
            ax.scatter(*zip(*bad), s=30, color=ORANGE, marker="x", linewidths=1.6, label="wrong", zorder=3)
        acc = len(ok) / max(1, len(rows))
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlim(0, max(w["start_sec"] for w in rows) + 1.5)
        ax.set_title(f"{vid}  (true: {names[true]},  {acc:.0%} of windows correct)", fontsize=9.5)
        _clean(ax, grid_axis="x")
        ax.tick_params(axis="x", labelsize=8)
    axes[-1, 0].set_xlabel("time in the video (seconds)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for a in axes[:, 0]:                      # 범례에 두 종류가 다 있는 축을 찾는다
        h, l = a.get_legend_handles_labels()
        if len(l) > len(labels):
            handles, labels = h, l
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=8.5)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
