"""
plot_training_metrics.py - training curves from the queue results folder.

Reads the training_log.csv that every run already has (no W&B needed):
    <results>/<run>/single/training_log.csv
    <results>/<run>/pretrain/training_log.csv + finetune/training_log.csv  (two-stage)

Usage
    # per run -> one figure <run>/plots/training_curves.svg/.png
    python tools/plot_training_metrics.py runs/results
    python tools/plot_training_metrics.py runs/results --runs s1_base_a s1_twostage
    python tools/plot_training_metrics.py runs/results/s1_base_a        # one run folder

    # compare runs (val loss, mIoU, IoU per class) -> <results>/plots_compare/<name>.png/.pdf
    python tools/plot_training_metrics.py runs/results --compare s1_base_a s1_lr6e-5 s1_lr2.4e-4 --name lr
    python tools/plot_training_metrics.py runs/results --compare "s1_base_*" --name seeds

Output: SVG (text kept as text, no font family, so you set the font in Inkscape)
and PNG. Colours: per-class curves use --palette paper (default), purples, or 4
hex colours for 1L,2L,3L,Bulk. Other panels: one curve -> #800080, two curves
(e.g. train/val loss) -> #800080 and #da70d6.

Columns used (as written by train_v6_deeplab): train_loss, val_loss, val_mIoU,
IoU_k / Recall_k / Precision_k (k = 1..4 -> 1L, 2L, 3L, Bulk) and selection_score,
all on the synthetic validation set; extra sets (real/..., overlap/...) are not
plotted. Axes and text are black, no grid. The zoom of IoU per class is an inset.

Learning rate: not in training_log.csv. Export it from W&B (panel "lr" -> Export
-> CSV) and put the CSV in the run folder (any name); it is found automatically.
"""
import argparse
import fnmatch
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import re

CLASSES = {1: "1L", 2: "2L", 3: "3L", 4: "Bulk"}
# Class k always gets the same colour in every figure. Filled by set_palette().
CLASS_COLOURS = {}
RUN_COLOURS = []
RUN_STYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
INK = MUTED = "black"
# panels that are not per class: 1 curve -> PAIR[0]; 2 curves -> PAIR[0], PAIR[1]
PAIR = ["#800080", "#da70d6"]

# Named palettes: 4 class colours (1L, 2L, 3L, Bulk).
PALETTES = {
    # sequential purple: 1L light -> Bulk dark (layer number is ordered)
    "purples": [matplotlib.colormaps["Purples"](v) for v in (0.45, 0.62, 0.80, 0.97)],
    # paper palette (same as the layer maps)
    "paper": [
        "#9B1F8F",  # 1L
        "#00A676",  # 2L
        "#2B3FD6",  # 3L
        "#FFC300",  # bulk
        ],
    
}


def set_palette(spec: str):
    """spec = a name in PALETTES or 4 comma-separated hex colours (1L,2L,3L,Bulk)."""
    if spec in PALETTES:
        cols = PALETTES[spec]
    else:
        cols = [c.strip() for c in spec.split(",")]
        if len(cols) != 4:
            raise SystemExit("--palette needs a name (purples, paper) or 4 hex colours "
                             "for 1L,2L,3L,Bulk, e.g. '#c9b3e6,#9b72cf,#6a3fa0,#3b1d63'")
    cols = [matplotlib.colors.to_hex(c) for c in cols]
    CLASS_COLOURS.clear()
    CLASS_COLOURS.update(dict(zip(CLASSES, cols)))
    # runs in --compare: the 4 class colours, then two extra shades; line styles
    # also differ, so runs stay distinguishable in a single-hue palette
    RUN_COLOURS[:] = cols + [matplotlib.colors.to_hex(matplotlib.colormaps["Greys"](v))
                             for v in (0.55, 0.85)]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
    "text.color": "black", "axes.edgecolor": "black", "axes.labelcolor": "black",
    "axes.titlecolor": "black", "xtick.color": "black", "ytick.color": "black",
    "legend.labelcolor": "black", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "legend.frameon": False,
    "svg.fonttype": "none",   # SVG text stays editable text, not glyph paths
})


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_run(run_dir: Path):
    """Return (df indexed by global epoch, list of stage-boundary epochs) or None.
    A learning-rate CSV exported from W&B in the run folder is merged as column 'lr'."""
    stages = {}
    single = run_dir / "single" / "training_log.csv"
    if single.exists():
        stages["single"] = _read(single)
    else:
        for stage in ("pretrain", "finetune"):
            f = run_dir / stage / "training_log.csv"
            if f.exists():
                stages[stage] = _read(f)
    if not stages:
        logs = list(run_dir.rglob("training_log*.csv"))
        if len(logs) != 1:
            return None
        stages["single"] = _read(logs[0])

    parts, bounds = [], []
    for stage, df in stages.items():
        if parts:
            # finetune epochs continue after pretrain if global_epoch was not offset
            if df.index.min() <= parts[-1].index.max():
                df.index = df.index + parts[-1].index.max()
            bounds.append(df.index.min() - 0.5)
        parts.append(df)
    out = pd.concat(parts)
    lr = read_wandb_lr(run_dir, stages)
    if lr is not None and "lr" not in out:
        out["lr"] = lr
    return out, bounds


def read_wandb_lr(run_dir: Path, stages: dict):
    """Find a W&B 'export CSV' with a '<run> - lr' column in the run folder (or its
    stage folders) and return it as a Series on the global-epoch index.
    The W&B 'epoch' is matched to the 'epoch' column of training_log.csv of the stage
    named in the column ('...-pretrain - lr', '...-finetune - lr', '...-single - lr')."""
    files = list(run_dir.glob("*.csv")) + [f for d in stages for f in (run_dir / d).glob("*.csv")]
    pieces = []
    for f in files:
        if f.name in ("training_log.csv", "summary.csv"):
            continue
        try:
            head = pd.read_csv(f, nrows=0).columns
        except Exception:
            continue
        lr_cols = [c for c in head if re.search(r"(^|\W)lr$", c.strip().lower())
                   and "__" not in c]
        if not lr_cols:
            continue
        x = next((c for c in ("epoch", "global_epoch") if c in head), None)
        if x is None:
            print(f"  [warn] {f.name}: has a learning-rate column but no 'epoch' column")
            continue
        w = pd.read_csv(f).apply(pd.to_numeric, errors="coerce")
        for c in lr_cols:
            stage = next((s for s in stages if s in c.lower()), next(iter(stages)))
            sdf = stages[stage]
            if "epoch" in sdf and x == "epoch":  # W&B epoch -> global epoch of this stage
                to_global = pd.Series(sdf.index.values, index=sdf["epoch"].values)
                ser = w.set_index(x)[c].dropna()
                ser.index = ser.index.map(to_global)
                ser = ser[ser.index.notna()]
            else:
                ser = w.set_index(x)[c].dropna()
            pieces.append(ser)
        print(f"  learning rate from {f.relative_to(run_dir)}")
    if not pieces:
        return None
    lr = pd.concat(pieces)
    return lr[~lr.index.duplicated(keep="last")].sort_index()


def _read(path: Path):
    df = pd.read_csv(path)
    x = "global_epoch" if "global_epoch" in df.columns else "epoch"
    df = df.apply(pd.to_numeric, errors="coerce").set_index(x)
    return df[~df.index.duplicated(keep="last")].sort_index()


def lr_column(df):
    for c in df.columns:
        if c.lower() in ("lr", "learning_rate") or c.lower().endswith("/lr"):
            return c
    return None


def best_epoch(df, bounds=()):
    if bounds:  # the saved model comes from the last stage
        df = df[df.index > bounds[-1]]
    col = "selection_score" if "selection_score" in df else "val_mIoU"
    s = df[col].dropna() if col in df else None
    return None if s is None or s.empty else s.idxmax()


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def line(ax, s, **kw):
    s = s.dropna()
    if len(s) > 1:  # break the line where epochs are missing (e.g. pretrain -> finetune)
        gaps = s.index[1:][(s.index[1:] - s.index[:-1]) > 1.5]
        if len(gaps):
            s = pd.concat([s, pd.Series(float("nan"), index=gaps - 0.5)]).sort_index()
    if not s.empty:
        ax.plot(s.index, s.values, **kw)


def mark(ax, best, bounds):
    for b in bounds:
        ax.axvline(b, color=MUTED, lw=0.8, ls="-")
    if best is not None:
        ax.axvline(best, color=MUTED, lw=0.8, ls=":")


FORMATS = ["svg", "png"]


SVG_NS = "http://www.w3.org/2000/svg"


def strip_svg_fonts(path: Path):
    """Make the SVG text easy to edit in Inkscape.

    1. Remove font family/weight/style (only the size is kept, so the layout
       does not move); the font is chosen in Inkscape.
    2. Take every <text> out of matplotlib's deep group nesting (tick labels sit
       5 groups deep, next to the tick marks) and put it in one flat group per
       role: tick_labels, axis_labels, titles, legend. Matplotlib writes text
       in absolute figure coordinates, so positions do not change.
    """
    import xml.etree.ElementTree as ET
    txt = path.read_text(encoding="utf-8")
    # matplotlib writes e.g.  font: 400 8px 'DejaVu Sans'  or  font-family: ...
    txt = re.sub(r"font:\s*(?:[^;\"]*?\s)?([\d.]+px)[^;\"]*", r"font-size: \1", txt)
    txt = re.sub(r"font-(?:family|weight|style|stretch):[^;\"]*;?\s*", "", txt)
    path.write_text(txt, encoding="utf-8")

    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(path)
    root = tree.getroot()
    parent = {c: p for p in root.iter() for c in p}
    tag = lambda e: e.tag.split("}")[-1]

    def has_transform(e):  # stop if an ancestor moves its children
        while e in parent:
            e = parent[e]
            if e.get("transform"):
                return True
        return False

    def role(e):
        ids = []
        while e in parent:
            e = parent[e]
            ids.append(e.get("id") or "")
        joined = " ".join(ids)
        if "xtick" in joined or "ytick" in joined:
            return "tick_labels"
        if "legend" in joined:
            return "legend"
        if "matplotlib.axis" in joined:
            return "axis_labels"
        return "titles"

    groups = {}
    for t in [e for e in root.iter() if tag(e) == "text"]:
        if has_transform(t):
            continue
        tr = t.get("transform", "")
        if re.fullmatch(r"rotate\(-?0(\.0+)? [^)]*\)", tr):  # rotate(-0 x y) = nothing
            del t.attrib["transform"]
        r = role(t)
        if r not in groups:
            groups[r] = ET.Element(f"{{{SVG_NS}}}g", {"id": r})
        wrapper = parent[t]
        wrapper.remove(t)
        groups[r].append(t)
        # drop the now empty matplotlib wrapper group
        if tag(wrapper) == "g" and len(wrapper) == 0 and wrapper in parent:
            parent[wrapper].remove(wrapper)
    for r in ("tick_labels", "axis_labels", "titles", "legend"):
        if r in groups:
            root.append(groups[r])
    tree.write(path, encoding="utf-8", xml_declaration=True)


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        f = out_dir / f"{name}.{ext}"
        try:
            fig.savefig(f, dpi=200, bbox_inches="tight")
        except OSError as e:  # on Windows: file open in a viewer / Inkscape
            print(f"  [warn] could not write {f.name} ({e.strerror}); "
                  f"is it open in another program? Close it and run again.")
            continue
        if ext == "svg":
            strip_svg_fonts(f)
    plt.close(fig)
    print(f"  -> {out_dir / name}.{{{','.join(FORMATS)}}}")


def per_class_panel(ax, df, prefix, title):
    for k, lab in CLASSES.items():
        c = f"{prefix}{k}"
        if c in df:
            line(ax, df[c], color=CLASS_COLOURS[k], label=lab)
    ax.set_title(title)
    ax.set_ylim(0, 1.02)


# ----------------------------------------------------------------------------
# one run (synthetic training/validation only)
# ----------------------------------------------------------------------------
def iou_inset(ax, df, best, bounds):
    """Zoom of the converged part (every class > 0.9) as an inset in the IoU panel."""
    cols = [f"IoU_{k}" for k in CLASSES if f"IoU_{k}" in df]
    ok = df[cols].min(axis=1) > 0.94 if cols else pd.Series(dtype=bool)
    if not ok.any():
        return
    start = ok.idxmax()
    tail = df.loc[start:, cols]
    ins = ax.inset_axes([0.33, 0.16, 0.62, 0.5])
    for k in CLASSES:
        if f"IoU_{k}" in tail:
            line(ins, tail[f"IoU_{k}"], color=CLASS_COLOURS[k], lw=1.2)
    ins.set_xlim(start, df.index.max())
    ins.set_ylim(max(0.0, tail.min().min() - 0.005), min(1.0, tail.max().max() + 0.003))
    ins.tick_params(labelsize=6, length=2)
    for side in ("top", "right"):
        ins.spines[side].set_visible(True)
    mark(ins, best, bounds)


def plot_run(name, df, bounds, out_dir):
    """All curves of one run in one figure -> <run>/plots/training_curves.svg/.png"""
    best = best_epoch(df, bounds)
    lr = lr_column(df)
    empty = pd.Series(dtype=float)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), constrained_layout=True)
    a = list(axes.flat)

    line(a[0], df.get("train_loss", empty), color=PAIR[0], label="train")
    line(a[0], df.get("val_loss", empty), color=PAIR[1], label="val")
    a[0].set_title("Loss"); a[0].legend()

    line(a[1], df.get("val_mIoU", empty), color=PAIR[0])
    a[1].set_title("Val mIoU"); a[1].set_ylim(0, 1.02)

    per_class_panel(a[2], df, "IoU_", "Val IoU per class")
    iou_inset(a[2], df, best, bounds)
    per_class_panel(a[3], df, "Recall_", "Val recall per class")
    per_class_panel(a[4], df, "Precision_", "Val precision per class")

    used = a[:5]
    if lr:
        line(a[5], df[lr], color=PAIR[0])
        # a[5].set_yscale("log")
        a[5].set_title("Learning rate")
        used = a
    else:
        a[5].axis("off")
        print("  [info] no learning rate found (put the W&B lr export CSV in the run folder)")

    for ax in used:
        mark(ax, best, bounds)
        ax.set_xlabel("Epoch")
    h, l = a[2].get_legend_handles_labels()
    fig.legend(h, l, loc="outside right center", title="Class", alignment="left")
    fig.suptitle(name, x=0.01, ha="left")
    save(fig, out_dir, "training_curves")


# ----------------------------------------------------------------------------
# comparison
# ----------------------------------------------------------------------------
def plot_compare(runs, out_dir, name):
    panels = [("val_loss", "Val loss", False), ("val_mIoU", "Val mIoU", True)] + \
             [(f"IoU_{k}", f"IoU {lab}", True) for k, lab in CLASSES.items()]
    # 1-2 runs: the same two purples as the single-run plots; more: palette + styles
    colours = PAIR if len(runs) <= 2 else RUN_COLOURS
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), constrained_layout=True)
    for ax, (col, title, unit) in zip(axes.flat, panels):
        for i, (rname, (df, bounds)) in enumerate(runs.items()):
            if col in df:
                line(ax, df[col], color=colours[i], ls=RUN_STYLES[i], label=rname)
                b = best_epoch(df, bounds)
                if b is not None and b in df.index and pd.notna(df.at[b, col]):
                    ax.plot([b], [df.at[b, col]], "o", ms=4, color=colours[i],
                            mec="white", mew=1)
        ax.set_title(title); ax.set_xlabel("Epoch")
        if unit:
            ax.set_ylim(0, 1.02)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 6))
    fig.suptitle(f"{name}   (dot = best epoch of each run)", x=0.01, ha="left")
    save(fig, out_dir, name)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path,
                    help="results folder with one subfolder per run, or one run folder")
    ap.add_argument("--runs", nargs="+", help="run names or patterns (default: all)")
    ap.add_argument("--compare", nargs="+", help="run names or patterns to overlay (max 6)")
    ap.add_argument("--name", default="comparison", help="file name for --compare")
    ap.add_argument("--palette", default="paper",
                    help="per-class colours: paper (default), purples, or 4 hex colours "
                         "for 1L,2L,3L,Bulk")
    ap.add_argument("--formats", default="svg,png", help="e.g. svg,png,pdf")
    a = ap.parse_args()
    set_palette(a.palette)
    FORMATS[:] = [f.strip().lower() for f in a.formats.split(",")]

    def is_run(p: Path):
        return any((p / d / "training_log.csv").exists()
                   for d in ("single", "pretrain", "finetune"))

    if is_run(a.results):  # a single run folder was given
        a.results, a.runs = a.results.parent, [a.results.name]
    all_runs = sorted(p.name for p in a.results.iterdir() if p.is_dir()
                      and not p.name.startswith("plots"))

    def select(patterns):
        out = []
        for pat in patterns:
            out += [r for r in all_runs if fnmatch.fnmatch(r, pat) and r not in out]
        return out

    if a.compare:
        names = select(a.compare)
        if len(names) > 6:
            raise SystemExit(f"{len(names)} runs match; compare at most 6 at a time "
                             f"(more lines are not readable): {names}")
        runs = {}
        for r in names:
            res = load_run(a.results / r)
            if res is None:
                print(f"[skip] {r}: no training_log.csv")
            else:
                runs[r] = res
        if runs:
            plot_compare(runs, a.results / "plots_compare", a.name)
        return

    for r in select(a.runs) if a.runs else all_runs:
        res = load_run(a.results / r)
        if res is None:
            print(f"[skip] {r}: no training_log.csv")
            continue
        print(r)
        plot_run(r, *res, a.results / r / "plots")


if __name__ == "__main__":
    main()
