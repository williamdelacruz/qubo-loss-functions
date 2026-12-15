"""Generate the README illustration using the same loss profiles as Figure 1.

From the repository root:
    python -m experiments.calibration
    python -m figures.readme_overview

The output is written to docs/ without changing the manuscript figures.
"""
from pathlib import Path
import sys

# Also support: python figures/readme_overview.py
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures.figure_01 import loss_grids, BLUE, ORANGE, BLACK
from figures.plot_style import ROOT, settings, plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


def format_tick(value, position):
    return f'{value:g}'.replace('-', '\u2212')


def draw_zero_one(ax, x):
    """The original 0–1 loss includes the point at margin zero."""
    ax.plot([x[0], 0], [1, 1], color=BLACK, lw=1.8, ls='--',
            label='0–1 loss', zorder=3)
    ax.plot([0, x[-1]], [0, 0], color=BLACK, lw=1.8, ls='--', zorder=3)
    ax.plot(0, 1, 'o', color=BLACK, ms=5.5, zorder=4)
    ax.plot(0, 0, 'o', markerfacecolor='white', markeredgecolor=BLACK,
            markeredgewidth=1.25, ms=5.5, zorder=4)


def main():
    r, m, z, mse, mae, hinge, sh, qloss, cubic, sixth, bce1, bce0 = loss_grids()
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 13,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 14,
        'xtick.labelsize': 12.5,
        'ytick.labelsize': 12.5,
        'legend.fontsize': 11,
        'mathtext.default': 'it',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.edgecolor': '#9CA3AF',
        'text.color': BLACK,
        'axes.labelcolor': BLACK,
        'xtick.color': BLACK,
        'ytick.color': BLACK,
    })
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    fig.subplots_adjust(left=.065, right=.965, bottom=.10, top=.93,
                        wspace=.43, hspace=.52)
    panels = [
        ('Mean squared error', r, mse, 'Residual $r$', BLUE),
        ('Mean absolute error', r, mae, 'Residual $r$', BLUE),
        ('Hinge', m, hinge, 'Margin $m$', BLUE),
        ('Squared hinge', m, sh, 'Margin $m$', BLUE),
        ('$q$-loss', m, qloss, 'Margin $m$', BLUE),
        ('Binary cross-entropy', z, bce1, 'Probability $z$', BLUE),
        ('Cubic polynomial', m, cubic, 'Margin $m$', BLUE),
        ('Sixth-degree polynomial', m, sixth, 'Margin $m$', ORANGE),
    ]
    for i, (ax, (name, x, y, xlabel, color)) in enumerate(zip(axes.flat, panels)):
        ax.set_title(name, loc='left', pad=9)
        ax.plot(x, y, color=color, lw=2.9, solid_capstyle='round',
                label='$y=1$' if i == 5 else None, zorder=3)
        ax.set_xlabel(xlabel, labelpad=5)
        if i % 4 == 0:
            ax.set_ylabel('Loss value', labelpad=6)
        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.set_xticks([-2, -1, 0, 1, 2] if i != 5 else [0, .5, 1])
        ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
        ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(length=3, width=.75, pad=3, color='#9CA3AF')
        ax.grid(axis='y', color='#E0E3E7', lw=.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_linewidth(.8)
        if i < 5:
            # Leave a small margin below zero so zero-valued segments remain visible.
            upper = float(y.max())
            ax.set_ylim(-.035 * upper, 1.045 * upper)
        elif i == 5:
            ax.plot(z, bce0, color=ORANGE, lw=2.9, ls='--', label='$y=0$', zorder=3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.045 * max(float(bce1.max()), float(bce0.max())))
            ax.legend(loc='upper center', ncol=2, frameon=False,
                      handlelength=1.4, columnspacing=.8, borderaxespad=.25)
        else:
            draw_zero_one(ax, x)
            ax.set_ylim(min(0, float(y.min()))-.10, max(1, float(y.max()))+.14)
            ax.legend(loc='upper right', frameon=False, handlelength=1.6,
                      borderaxespad=.3)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes.flat:
        box = ax.get_tightbbox(renderer)
        if not (box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width
                and box.y1 <= fig.bbox.height):
            raise RuntimeError(f'Clipped panel: {ax.get_title(loc="left")}')
    out = ROOT / 'docs'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'loss_functions_overview.pdf')
    fig.savefig(out / 'loss_functions_overview.png', dpi=settings()['figures']['png_dpi'])
    plt.close(fig)


if __name__ == '__main__':
    main()
