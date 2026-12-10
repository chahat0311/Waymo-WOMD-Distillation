"""Render the presentation demo video from the JSON written by scripts/08_export_demo.py.

Needs only numpy + matplotlib + ffmpeg (no torch, no dataset), so it runs on any laptop.

    python demo/render_video.py results/demo/demo_scenes.json                    # best-ranked scene
    python demo/render_video.py results/demo/demo_scenes.json --scene 2 --out demo.mp4
    python demo/render_video.py results/demo/demo_scenes.json --stills           # PNG keyframes only (fast check)

Storyboard: title -> question -> scene + ego history -> 3 forecasters roll out 8 s side by side
(baseline | language-aware teacher + WOMD-R text | text-free distilled student) -> how distillation
works -> aggregate test results -> end card.
"""
import argparse
import json
import os
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("json")
ap.add_argument("--scene", type=int, default=0, help="index into the ranked scenes (0 = best)")
ap.add_argument("--out", default=None)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--title", default="Language as Privileged Information\nfor Motion Forecasting")
ap.add_argument("--subtitle", default="Waymo Open Motion Dataset  +  WOMD-Reasoning")
ap.add_argument("--authors", default="Chahat Gupta & Nida S")
ap.add_argument("--course", default="Deep Learning: Final Project")
ap.add_argument("--stills", action="store_true", help="write a few keyframes as PNG instead of the video")
ap.add_argument("--speed", type=float, default=1.0, help="<1 slows the rollout down")
args = ap.parse_args()

D = json.load(open(args.json))
S = D["scenes"][args.scene]
FPS = args.fps
W, H, DPI = 1920, 1080, 100

# ---------------------------------------------------------------- style
BG, INK, MUTED, GRID = "#fbfaf7", "#1d1d1f", "#6e6e73", "#e4e1da"
C = {"baseline": "#e8743b", "teacher": "#7b52c9", "student": "#1f78d1"}
NAME = {"baseline": "Baseline", "teacher": "Teacher", "student": "Distilled student"}
SUB = {"baseline": "motion only", "teacher": "motion + WOMD-R text", "student": "motion only · no text, no LLM"}
LANE = {1: "#c9c4b8", 2: "#c9c4b8", 3: "#d6cfe6", 4: "#dcd8cf", 5: "#9d978b", 6: "#e9d9b8", 7: "#d9534f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": GRID})


def to_screen(xy):
    """Ego frame (+x forward, +y left) -> screen (forward = up)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.stack([-xy[:, 1], xy[:, 0]], 1)


def yaw_screen(yaw):
    return yaw + np.pi / 2


def box(cx, cy, yaw, L, Wd):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[L / 2, Wd / 2], [L / 2, -Wd / 2], [-L / 2, -Wd / 2], [-L / 2, Wd / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [cx, cy]


# ---------------------------------------------------------------- scene geometry
gt = to_screen(S["gt"])
gt_yaw = yaw_screen(np.array(S["gt_yaw"]))
ego_hist = to_screen(S["ego"]["hist"])
T = len(gt)
MODELS = ["baseline", "teacher", "student"]
traj = {k: np.stack([to_screen(m) for m in S["models"][k]["traj"]]) for k in MODELS}   # (6,T,2)
prob = {k: np.array(S["models"][k]["prob"]) for k in MODELS}



def best_mode(k):
    e = np.linalg.norm(traj[k][:, -1] - gt[-1], axis=1)
    return int(e.argmin())


# camera: ground truth + history + each model's best and most confident mode, capped so a wild mode can't zoom out
core = np.concatenate([gt, ego_hist, [[0, 0]]])
c0 = (core.min(0) + core.max(0)) / 2
r0 = np.ptp(core, 0).max() / 2
extra = np.concatenate([traj[k][[best_mode(k), int(prob[k].argmax())]].reshape(-1, 2) for k in MODELS])
extra = extra[np.abs(extra - c0).max(1) < 1.8 * r0 + 20]
allp = np.concatenate([core, extra])
lo, hi = allp.min(0), allp.max(0)
ctr = (lo + hi) / 2
R = max(np.ptp(allp, 0).max() / 2 + 10, 26)


# ---------------------------------------------------------------- drawing helpers
def new_fig():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    return fig


def setup_map(ax, radius=R, center=ctr):
    ax.set_facecolor(BG)
    ax.set_xlim(center[0] - radius * 0.92, center[0] + radius * 0.92)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    for p in S["map"]:
        xy = to_screen(p["xy"])
        t = p["type"]
        if t == 6:
            ax.fill(xy[:, 0], xy[:, 1], color=LANE[6], alpha=0.5, lw=0, zorder=1)
        else:
            ax.plot(xy[:, 0], xy[:, 1], color=LANE.get(t, GRID), lw=2.2 if t == 5 else 1.4,
                    ls=(0, (4, 4)) if t == 4 else "-", zorder=1, solid_capstyle="round")
    for a in S["agents"]:
        h = to_screen(a["hist"])
        if len(h) == 0:
            continue
        ax.plot(h[:, 0], h[:, 1], color="#a8a39a", lw=1.2, zorder=2)
        x, y = h[-1]
        if a["type"] == 2:
            ax.add_patch(Circle((x, y), 0.6, color="#a8a39a", zorder=3))
        else:
            L, Wd = max(a["len"], 1.5), max(a["wid"], 0.8)
            ax.add_patch(Polygon(box(x, y, yaw_screen(a["yaw"]), L, Wd), closed=True, fc="#cfcac0", ec="#8e897f",
                                 lw=0.8, zorder=3))


def ego_patch(ax, x, y, yaw, color=INK, alpha=1.0):
    L, Wd = S["ego"]["len"] or 4.5, S["ego"]["wid"] or 2.0
    return ax.add_patch(Polygon(box(x, y, yaw, L, Wd), closed=True, fc=color, ec="white", lw=1.2, zorder=8, alpha=alpha))


def card(fig, title, body="", foot="", alpha=1.0, title_size=46):
    fig.clf()
    fig.patch.set_facecolor(BG)
    fig.text(0.5, 0.58, title, ha="center", va="center", fontsize=title_size, weight="bold", color=INK,
             alpha=alpha, linespacing=1.25)
    if body:
        fig.text(0.5, 0.38, body, ha="center", va="center", fontsize=24, color=MUTED, alpha=alpha, linespacing=1.5)
    if foot:
        fig.text(0.5, 0.12, foot, ha="center", va="center", fontsize=18, color=MUTED, alpha=alpha)


def fade(i, n, edge=10):
    return float(min(1.0, (i + 1) / edge, (n - i) / edge))


def wrap_qa(text, width, max_lines):
    """'Q: .. A: .. Q: .. A: ..' -> wrapped answer-first lines."""
    pairs = re.findall(r"Q:\s*(.*?)\s*A:\s*(.*?)(?=\s*Q:|$)", text)
    lines = []
    for q, a in pairs:
        for j, l in enumerate(textwrap.wrap(a, width)):
            lines.append(("• " if j == 0 else "  ") + l)
    return lines[:max_lines]


# ---------------------------------------------------------------- segments
def seg_title(writer, fig, secs=4.5):
    n = int(secs * FPS)
    foot = "   ·   ".join(x for x in [args.authors, args.course] if x)
    for i in range(n):
        card(fig, args.title, args.subtitle, foot, alpha=fade(i, n))
        writer.grab_frame(facecolor=BG)


def seg_card(writer, fig, title, body, secs=4.0, size=40):
    n = int(secs * FPS)
    for i in range(n):
        card(fig, title, body, alpha=fade(i, n), title_size=size)
        writer.grab_frame(facecolor=BG)


def seg_history(writer, fig, secs=6.0):
    """Single big map: the observed second of history plays, then holds."""
    fig.clf(); fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.03, 0.05, 0.52, 0.86])
    hc = np.array([0.0, 8.0])                                        # ego near the bottom third, looking ahead
    setup_map(ax, 32.0, hc)
    trail, = ax.plot([], [], color=INK, lw=3, zorder=7, solid_capstyle="round")
    ego = [None]
    fig.text(0.64, 0.84, "The scene", fontsize=40, weight="bold")
    fig.text(0.64, 0.775, f"Waymo scenario {S['sid']}", fontsize=18, color=MUTED)
    info = [f"Ego vehicle (black) moving at {S['speed']:.1f} m/s",
            "Grey: nearby agents and their last second",
            "Lines: lanes, road edges and crosswalks",
            "",
            "Every model sees only this",
            "1.1 s of history and must",
            "forecast the next 8 s."]
    for j, l in enumerate(info):
        fig.text(0.64, 0.66 - j * 0.055, l, fontsize=22, color=INK if j >= 4 else MUTED, weight="bold" if j >= 4 else None)  # noqa: E501
    tclock = fig.text(0.04, 0.95, "", fontsize=18, color=MUTED)
    n = int(secs * FPS)
    nh = len(ego_hist)
    for i in range(n):
        u = min(1.0, i / (0.55 * n))
        k = max(1, int(round(u * (nh - 1))) + 1)
        trail.set_data(ego_hist[:k, 0], ego_hist[:k, 1])
        if ego[0] is not None:
            ego[0].remove()
        p = ego_hist[k - 1]
        yaw = np.arctan2(*(ego_hist[k - 1] - ego_hist[max(0, k - 2)])[::-1]) if k > 1 else np.pi / 2
        ego[0] = ego_patch(ax, p[0], p[1], yaw)
        tclock.set_text(f"t = {-(nh - k) * 0.1:+.1f} s   (observed)")
        writer.grab_frame(facecolor=BG)


def seg_rollout(writer, fig, secs=11.0, hold=5.0, still_at=None):
    """Three panels roll out the 8 s future: predictions grow, ego follows the ground truth."""
    fig.clf(); fig.patch.set_facecolor(BG)
    fig.text(0.02, 0.968, "Same scene, three forecasters, six guesses each, 8 s ahead", fontsize=26,
             weight="bold", va="center")
    axes, arts = {}, {}
    x0s = [0.02, 0.35, 0.68]
    for k, x0 in zip(MODELS, x0s):
        ax = fig.add_axes([x0, 0.27, 0.30, 0.62])
        setup_map(ax)
        ax.plot(ego_hist[:, 0], ego_hist[:, 1], color=INK, lw=3, zorder=7)
        fig.text(x0 + 0.002, 0.925, NAME[k], fontsize=24, weight="bold", color=C[k], va="center")
        fig.text(x0 + 0.002, 0.895, SUB[k], fontsize=15, color=MUTED, va="center")
        lines = []
        for m in range(traj[k].shape[0]):
            a = 0.3 + 0.7 * prob[k][m] / prob[k].max()
            ln, = ax.plot([], [], color=C[k], lw=1.5 + 2.0 * prob[k][m] / prob[k].max(), alpha=a, zorder=5,
                          solid_capstyle="round")
            lines.append(ln)
        g, = ax.plot([], [], color=INK, lw=2.4, ls=(0, (5, 3)), zorder=6)
        score = ax.text(0.03, 0.03, "", transform=ax.transAxes, fontsize=20, weight="bold", color=C[k],
                        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C[k], lw=1.5), zorder=20)
        axes[k], arts[k] = ax, dict(lines=lines, gt=g, score=score, ego=None, ends=[])
    # legend
    lg = fig.add_axes([0.02, 0.225, 0.96, 0.03]); lg.axis("off")
    items = [("solid", INK, "observed history"), ("dash", INK, "what actually happened (ground truth)"),
             ("solid", MUTED, "predicted futures (thicker = more confident)"), ("star", INK, "true position at 8 s")]
    for (st, col, lab), xx in zip(items, [0.01, 0.17, 0.45, 0.76]):
        if st == "star":
            lg.scatter([xx + 0.015], [0.5], marker="*", s=220, color=col, transform=lg.transAxes)
        else:
            lg.plot([xx, xx + 0.03], [0.5, 0.5], color=col, lw=2.5, ls="-" if st == "solid" else (0, (5, 3)),
                transform=lg.transAxes)
        lg.text(xx + 0.038, 0.5, lab, va="center", fontsize=15, color=MUTED, transform=lg.transAxes)
    # WOMD-R text panel (what only the teacher reads)
    tp = fig.add_axes([0.02, 0.02, 0.96, 0.19]); tp.axis("off")
    tp.add_patch(FancyBboxPatch((0.0, 0.02), 1.0, 0.96, boxstyle="round,pad=0,rounding_size=0.02",
                                transform=tp.transAxes, fc="#f2eefa", ec=C["teacher"], lw=1.5))
    tp.text(0.012, 0.86, "WOMD-R text the teacher reads", fontsize=17, weight="bold", color=C["teacher"],
            transform=tp.transAxes, va="center")
    tp.text(0.988, 0.86, "the distilled student never sees this, in training or at test time",
            fontsize=15, color=MUTED, transform=tp.transAxes, va="center", ha="right", style="italic")
    txt = S.get("text", {})
    cols = [("Intention", txt.get("intention", "")), ("Interaction", txt.get("interaction", "")),
            ("Ego / surroundings", " ".join(x for x in [txt.get("ego", ""), txt.get("sur", "")] if x))]
    cols = [(h, t) for h, t in cols if t]
    for j, (head, t) in enumerate(cols[:3]):
        cx = 0.012 + j * (0.976 / max(len(cols[:3]), 1))
        tp.text(cx, 0.66, head, fontsize=14, weight="bold", color=INK, transform=tp.transAxes, va="center")
        for r, l in enumerate(wrap_qa(t, 62 if len(cols) >= 3 else 95, 4)):
            tp.text(cx, 0.48 - r * 0.15, l, fontsize=13.5, color=INK, transform=tp.transAxes, va="center")
    clock = fig.text(0.98, 0.968, "", ha="right", va="center", fontsize=22, weight="bold", color=MUTED)

    n_roll, n_hold = int(secs / args.speed * FPS), int(hold * FPS)
    frames = range(n_roll + n_hold) if still_at is None else [int(still_at * (n_roll + n_hold - 1))]
    for i in frames:
        u = min(1.0, i / max(n_roll - 1, 1))
        u = 0.5 - 0.5 * np.cos(np.pi * u)                                # ease in/out
        tf = u * (T - 1)
        k_ = int(np.floor(tf)); fr = tf - k_
        for k in MODELS:
            A = arts[k]
            for m, ln in enumerate(A["lines"]):
                tr = traj[k][m]
                pts = np.vstack([[0, 0], tr[:k_ + 1], tr[k_] + fr * (tr[min(k_ + 1, T - 1)] - tr[k_])])
                ln.set_data(pts[:, 0], pts[:, 1])
            gp = np.vstack([[0, 0], gt[:k_ + 1]])
            A["gt"].set_data(gp[:, 0], gp[:, 1])
            if A["ego"] is not None:
                A["ego"].remove()
            p = gt[k_] + fr * (gt[min(k_ + 1, T - 1)] - gt[k_])
            A["ego"] = ego_patch(axes[k], p[0], p[1], gt_yaw[k_], alpha=0.9 if i < n_roll else 0.35)
            if i >= n_roll and not A["ends"]:
                bm = best_mode(k)
                e = traj[k][bm, -1]
                A["ends"] += [axes[k].scatter(*gt[-1], s=380, marker="*", color=INK, ec="white", lw=1.2, zorder=12),
                              axes[k].scatter(*e, s=90, color=C[k], ec="white", lw=1.5, zorder=12),
                              axes[k].plot([e[0], gt[-1][0]], [e[1], gt[-1][1]], color=C[k], lw=1.2, ls=":",
                                           zorder=11)[0]]
                A["score"].set_text(f"miss at 8 s: {S['models'][k]['minFDE8']:.2f} m")
        clock.set_text(f"t = +{tf * 0.1:.1f} s")
        writer.grab_frame(facecolor=BG)


def seg_how(writer, fig, secs=7.0):
    n = int(secs * FPS)
    for i in range(n):
        a = fade(i, n)
        fig.clf(); fig.patch.set_facecolor(BG)
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.text(0.5, 0.88, "How the student learns without text", ha="center", fontsize=38, weight="bold", alpha=a)

        def node(x, y, w, h, t, col, sub=""):
            ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                        fc="white", ec=col, lw=2.5, alpha=a))
            ax.text(x, y + (0.02 if sub else 0), t, ha="center", va="center", fontsize=22, weight="bold", color=col,
                    alpha=a)
            if sub:
                ax.text(x, y - 0.035, sub, ha="center", va="center", fontsize=15, color=MUTED, alpha=a)

        node(0.2, 0.62, 0.24, 0.12, "Motion history", INK, "map + agents, 1.1 s")
        node(0.2, 0.40, 0.24, 0.12, "WOMD-R text", C["teacher"], "training only")
        node(0.55, 0.51, 0.22, 0.14, "Teacher", C["teacher"], "language-aware")
        node(0.85, 0.66, 0.22, 0.14, "Student", C["student"], "motion only")
        node(0.85, 0.30, 0.22, 0.12, "8 s forecast", INK, "6 modes")
        kw = dict(arrowstyle="-|>", lw=2.2, mutation_scale=20, alpha=a)
        ax.annotate("", (0.44, 0.53), (0.32, 0.60), arrowprops=dict(color=INK, **kw))
        ax.annotate("", (0.44, 0.49), (0.32, 0.42), arrowprops=dict(color=C["teacher"], **kw))
        ax.annotate("", (0.74, 0.66), (0.32, 0.64), arrowprops=dict(color=INK, connectionstyle="arc3,rad=-0.12", **kw))
        ax.annotate("", (0.74, 0.62), (0.66, 0.54), arrowprops=dict(color=C["teacher"], ls="--", **kw))
        ax.text(0.715, 0.545, "distill\n(features +\ntrajectories)", fontsize=14, color=C["teacher"], alpha=a,
                ha="left", va="top")
        ax.annotate("", (0.85, 0.37), (0.85, 0.59), arrowprops=dict(color=C["student"], **kw))
        ax.text(0.5, 0.12, "At test time only the student runs: no WOMD-R text, no language model.",
                ha="center", fontsize=24, color=INK, alpha=a)
        writer.grab_frame(facecolor=BG)


def seg_results(writer, fig, secs=8.0):
    """Teacher better than baseline -> 3 bars + % of gap recovered.
    Otherwise -> focus on baseline vs student (teacher reported in the footnote)."""
    sm = D["summary"]
    M8 = "minFDE6@8s"
    teacher_helps = sm["teacher"].get(M8, np.inf) < sm["baseline"].get(M8, -np.inf)
    shown = MODELS if teacher_helps else ["baseline", "student"]
    mets = [("minADE6", "minADE₆ (m)"), (M8, "minFDE₆ at 8 s (m)")]
    if teacher_helps and sm.get("gap_recovered") is not None:
        line = f"The text-free student recovers {sm['gap_recovered'] * 100:.0f}% of the teacher's gain over the baseline."
    else:
        b, st = sm["baseline"][M8], sm["student"][M8]
        rel = (b - st) / b * 100
        line = (f"Distillation cuts the 8 s error by {rel:.1f}% over the baseline, with no text at test time."
                if rel > 0 else f"The distilled student is {-rel:.1f}% worse than the baseline at 8 s.")
    n = int(secs * FPS)
    for i in range(n):
        a = fade(i, n)
        grow = min(1.0, i / (0.35 * n))
        grow = 0.5 - 0.5 * np.cos(np.pi * grow)
        fig.clf(); fig.patch.set_facecolor(BG)
        fig.text(0.5, 0.92, f"Across the whole test split  ({D['n_test']:,} scenes)", ha="center", fontsize=36,
                 weight="bold", alpha=a)
        for j, (key, lab) in enumerate(mets):
            ax = fig.add_axes([0.08 + j * 0.46, 0.2, 0.38, 0.6])
            ax.set_facecolor(BG)
            vals = [sm[k].get(key, np.nan) for k in shown]
            ax.bar(range(len(shown)), [v * grow for v in vals], color=[C[k] for k in shown], width=0.62, alpha=a)
            for x, v in enumerate(vals):
                ax.text(x, v * grow + max(vals) * 0.02, f"{v:.2f}", ha="center", fontsize=20, weight="bold",
                        alpha=a * grow)
            ax.set_xticks(range(len(shown))); ax.set_xticklabels([NAME[k] for k in shown], fontsize=17)
            ax.set_xlim(-0.6, len(shown) - 0.4)
            ax.set_ylim(0, max(vals) * 1.18); ax.tick_params(axis="y", labelsize=13, colors=MUTED)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.set_title(lab + "   (lower is better)", fontsize=19, color=MUTED, loc="left", alpha=a)
        fig.text(0.5, 0.1, line, ha="center", fontsize=24, weight="bold", color=C["student"], alpha=a * grow)
        ns = sm["student"].get("n_seeds", 1)
        foot = f"{D['arch']} · student = {D['variant']} · mean over {ns} seed(s)"
        if not teacher_helps:
            foot += f" · teacher (gold text): {sm['teacher'][M8]:.2f} m at 8 s"
        foot += " · ego-only metrics on our WOMD-R test split, not leaderboard-comparable"
        fig.text(0.5, 0.045, foot, ha="center", fontsize=14, color=MUTED, alpha=a)
        writer.grab_frame(facecolor=BG)


# ---------------------------------------------------------------- main
def run(writer, fig):
    seg_title(writer, fig)
    seg_card(writer, fig, "Can a forecaster learn from language\nit will never see at test time?",
             "WOMD-Reasoning adds question-answer text to each Waymo scene.\n"
             "We train a teacher that reads it, then distill it into a student that does not.", secs=6)
    seg_history(writer, fig)
    seg_rollout(writer, fig)
    seg_how(writer, fig)
    seg_results(writer, fig)
    seg_card(writer, fig, "Thank you", "Questions?", secs=3, size=52)


class StillWriter:
    def __init__(self, prefix):
        self.prefix, self.i = prefix, 0

    def grab_frame(self, **kw):
        plt.gcf().savefig(f"{self.prefix}_{self.i:02d}.png", dpi=DPI, facecolor=BG)
        self.i += 1


fig = new_fig()
base = os.path.splitext(args.out or os.path.join(os.path.dirname(os.path.abspath(args.json)), f"demo_{S['sid']}"))[0]
if args.stills:
    w = StillWriter(base + "_still")
    card(fig, args.title, args.subtitle, "   ·   ".join(x for x in [args.authors, args.course] if x)); w.grab_frame()
    for u in (0.35, 1.0):
        seg_rollout(w, fig, still_at=u)
    print("stills ->", base + "_still_*.png")
else:
    out = base + ".mp4"
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=-1,
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20"])
    with writer.saving(fig, out, dpi=DPI):
        run(writer, fig)
    print("video ->", out)
