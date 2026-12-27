"""Matplotlib figures for the ledger-scoped continuation review."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def trajectories(costs, colors, markers, settings):
    fig, ax = plt.subplots(figsize=settings["figsize"], layout="constrained")
    annual = costs.loc[~costs["Period"].str.contains("-")]
    for family, data in annual.groupby("Family"):
        color = colors[family]
        chosen = data.loc[data["Preferred"]].sort_values("Period")
        ax.plot(chosen["Unweighted cost"], chosen["Bottom pH nRMSE"], color=color, linewidth=1.5)
        for row in data.to_dict("records"):
            ax.scatter(row["Unweighted cost"], row["Bottom pH nRMSE"],
                       color=color, marker=markers[int(row["Period"])], s=settings["marker_size"],
                       alpha=1 if row["Preferred"] else settings["alternate_alpha"], zorder=3)
    handles = [Line2D([], [], color=color, label=family) for family, color in colors.items()]
    handles += [Line2D([], [], color="0.25", marker=marker, linestyle="", label=str(year))
                for year, marker in markers.items()]
    ax.legend(handles=handles, loc=settings["legend_loc"], ncol=settings["legend_columns"])
    ax.set(**{key: settings[key] for key in ("title", "xlabel", "ylabel", "xlim", "ylim")
              if settings[key] is not None})
    ax.grid(alpha=0.2)
    return fig, ax


def heatmap(data, value, annotation, settings, period, targets):
    colors = data.pivot(index="Run Name", columns="label", values=value)
    labels = data.pivot(index="Run Name", columns="label", values=annotation)
    present = [label for label in targets if label in colors]
    colors = colors.loc[:, present]
    labels = labels.reindex_like(colors)
    fig, ax = plt.subplots(figsize=settings["figsize"], layout="constrained")
    cmap = plt.get_cmap(settings["cmap"]).copy()
    cmap.set_bad("#eeeeee")
    vmin, vmax = settings["vmin"], settings["vmax"]
    if value == "normalized_bias":
        matrix = colors.to_numpy()
        extent = max(0.01, float(np.abs(matrix[np.isfinite(matrix)]).max())) if np.isfinite(matrix).any() else 1
        vmin, vmax = (-extent if vmin is None else vmin), (extent if vmax is None else vmax)
        scale = {"norm": TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)}
    else:
        scale = {"vmin": vmin, "vmax": vmax}
    img = ax.imshow(colors.to_numpy(), cmap=cmap, aspect="auto", **scale)
    for (i, j), score in np.ndenumerate(labels.to_numpy()):
        rgba = cmap(img.norm(colors.iat[i, j]))
        dark = np.dot(rgba[:3], [0.213, 0.715, 0.072]) < 0.43
        ax.text(j, i, format(score, settings["number_format"]) if np.isfinite(score) else "—",
                ha="center", va="center", color="white" if dark else "black",
                fontsize=settings["annotation_size"])
    ax.set_xticks(range(len(present)), present, rotation=settings["rotation"], ha="right")
    ax.set_yticks(range(len(colors)), colors.index)
    ax.set(title=settings["title"].format(period=period), xlabel=settings["xlabel"], ylabel=settings["ylabel"])
    fig.colorbar(img, ax=ax, label=settings["colorbar"])
    return fig, ax


def target_diagram(data, colors, settings, period, label):
    fig, ax = plt.subplots(figsize=settings["figsize"], layout="constrained")
    valid = data.dropna(subset=["target_x", "normalized_bias"])
    extent = np.abs(valid[["target_x", "normalized_bias"]].to_numpy()).max() if len(valid) else 1
    limit = max(1.15, extent * 1.15)
    for radius in settings["rings"]:
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="0.55" if radius == 1 else "0.8",
                                linewidth=1 if radius == 1 else 0.6))
    ax.axhline(0, color="0.7", linewidth=0.8)
    ax.axvline(0, color="0.7", linewidth=0.8)
    for family, group in valid.groupby("Family"):
        chosen = group.loc[group["Preferred"]]
        alternate = group.loc[~group["Preferred"]]
        ax.scatter(alternate["target_x"], alternate["normalized_bias"], color=colors[family],
                   alpha=settings["alternate_alpha"], s=settings["marker_size"] / 2, zorder=2)
        ax.scatter(chosen["target_x"], chosen["normalized_bias"], color=colors[family],
                   s=settings["marker_size"], edgecolors="0.25", linewidths=0.6, label=family, zorder=3)
    ax.set(aspect="equal", xlim=settings["xlim"] or (-limit, limit),
           ylim=settings["ylim"] or (-limit, limit), xlabel=settings["xlabel"], ylabel=settings["ylabel"],
           title=settings["title"].format(period=period, target=label))
    if valid["Preferred"].any():
        ax.legend(loc=settings["legend_loc"], fontsize=settings["legend_fontsize"])
    return fig, ax


def save_figure(fig, root, relative, *, enabled, dpi, extension):
    if enabled:
        path = Path(root) / f"{relative}.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
