"""Figure 1: analytic loss profiles and generated polynomial coefficients."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from figures.plot_style import settings, coefficients, save
from src import losses
from fractions import Fraction

BLUE = '#0072B2'
ORANGE = '#D55E00'
BLACK = '#202020'
GRID = '#C7C7C7'


def loss_grids():
    config = settings()
    spec = config['figures']['figure_01']
    enc = config['individual_losses']['encodings']
    r = np.linspace(*enc['residual']['interval'], spec['argument_points'])
    m = np.linspace(*enc['margin']['interval'], spec['argument_points'])
    z = np.linspace(*[float(Fraction(v)) for v in spec['probability_interval']], spec['argument_points'])
    q = float(Fraction(config['individual_losses']['q']))
    c = coefficients()
    mse, mae = r**2, np.abs(r)
    hinge = np.array([losses.hinge(v) for v in m])
    sh = hinge**2
    qloss = np.array([losses.q_loss(v, q) for v in m])
    cubic, sixth = (losses.polynomial(m, tuple(map(float, c[p]))) for p in (3, 6))
    bce_y1 = np.array([float(losses.bce_probability(float(v), 1)) for v in z])
    bce_y0 = np.array([float(losses.bce_probability(float(v), 0)) for v in z])
    return r, m, z, mse, mae, hinge, sh, qloss, cubic, sixth, bce_y1, bce_y0


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.4,
        'axes.titlesize': 9.0,
        'axes.labelsize': 8.4,
        'xtick.labelsize': 7.6,
        'ytick.labelsize': 7.6,
        'legend.fontsize': 7.3,
        'axes.linewidth': 0.7,
        'xtick.major.size': 2.8,
        'xtick.major.width': 0.65,
        'ytick.major.size': 2.8,
        'ytick.major.width': 0.65,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.facecolor': 'white',
        'mathtext.default': 'it',
    })


def clean_formatter(x, pos):
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f'{x:.2f}'.rstrip('0').rstrip('.')


FMT = FuncFormatter(clean_formatter)


def base_axes(ax, title, xlabel, ylim, xlim, xticks, yticks, show_ylabel=False):
    ax.set_title(title, loc='left', pad=2.5)
    ax.set_xlabel(xlabel, labelpad=1.5)
    if show_ylabel:
        ax.set_ylabel('Loss value', labelpad=2.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.xaxis.set_major_formatter(FMT)
    ax.yaxis.set_major_formatter(FMT)
    ax.grid(axis='y', color=GRID, linestyle=':', linewidth=0.5)
    ax.tick_params(direction='in', top=True, right=True, pad=2)
    for s in ax.spines.values():
        s.set_linewidth(0.7)
        s.set_color(BLACK)


def draw_zero_one(ax):
    ax.plot([-2, 0], [1, 1], color=BLACK, lw=1.0, zorder=4, label='0–1 loss')
    ax.plot([0, 2], [0, 0], color=BLACK, lw=1.0, zorder=4)
    ax.plot([0, 0], [0, 1], color=BLACK, lw=0.75, ls=':', zorder=3)
    ax.plot([0], [1], marker='o', ms=3.7, color=BLACK, zorder=5)
    ax.plot([0], [0], marker='o', ms=3.7, markerfacecolor='white',
            markeredgecolor=BLACK, markeredgewidth=0.9, zorder=5)


def main():
    style()
    r, m, z, mse, mae, hinge, sh, qloss, cubic, sixth, bce1, bce0 = loss_grids()

    fig, axs = plt.subplots(2, 4, figsize=(7.15, 3.95), constrained_layout=False)
    plt.subplots_adjust(left=0.085, right=0.98, bottom=0.11, top=0.95,
                        wspace=0.32, hspace=0.50)
    axs = axs.ravel()
    ticks_margin = [-2, -1, 0, 1, 2]

    # (a) MSE
    ax = axs[0]
    ax.plot(r, mse, color=BLUE, lw=1.55)
    base_axes(ax, '(a) MSE', r'Residual $r$', (-0.05, 4.15), (-2, 2), ticks_margin, [0, 1, 2, 3, 4], True)

    # (b) MAE
    ax = axs[1]
    ax.plot(r, mae, color=BLUE, lw=1.55)
    base_axes(ax, '(b) MAE', r'Residual $r$', (-0.03, 2.07), (-2, 2), ticks_margin, [0, 0.5, 1, 1.5, 2])

    # (c) Hinge
    ax = axs[2]
    ax.plot(m, hinge, color=BLUE, lw=1.55)
    base_axes(ax, '(c) Hinge', r'Margin $m$', (-0.05, 3.1), (-2, 2), ticks_margin, [0, 1, 2, 3])

    # (d) Squared hinge
    ax = axs[3]
    ax.plot(m, sh, color=BLUE, lw=1.55)
    base_axes(ax, '(d) Squared hinge', r'Margin $m$', (-0.15, 9.3), (-2, 2), ticks_margin, [0, 3, 6, 9])

    # (e) q-loss
    ax = axs[4]
    ax.plot(m, qloss, color=BLUE, lw=1.55)
    base_axes(ax, r'(e) $q$-loss', r'Margin $m$', (-0.05, 2.45), (-2, 2), ticks_margin, [0, 0.75, 1.5, 2.25], True)

    # (f) BCE
    ax = axs[5]
    ax.plot(z, bce1, color=BLUE, lw=1.4, ls='-', label=r'$y=1$')
    ax.plot(z, bce0, color=ORANGE, lw=1.4, ls='--', label=r'$y=0$')
    base_axes(ax, '(f) BCE', r'Probability $z$', (0, 4.8), (0, 1), [0, 0.25, 0.5, 0.75, 1], [0, 1, 2, 3, 4])
    ax.legend(loc='upper center', frameon=False, ncol=2, handlelength=1.8,
              handletextpad=0.35, columnspacing=0.8, borderaxespad=0.15)

    # (g) Cubic polynomial
    ax = axs[6]
    ax.plot(m, cubic, color=BLUE, lw=1.45, ls='--', label='Cubic', zorder=2)
    draw_zero_one(ax)
    base_axes(ax, '(g) Cubic polynomial', r'Margin $m$', (-0.22, 1.28), (-2, 2), ticks_margin, [0, 0.5, 1])
    h, l = ax.get_legend_handles_labels()
    # order: Cubic first, 0-1 loss second
    ax.legend([h[0], h[1]], [l[0], l[1]], loc='upper right', frameon=False,
              handlelength=1.8, handletextpad=0.35, borderaxespad=0.15)

    # (h) Sixth-degree polynomial
    ax = axs[7]
    ax.plot(m, sixth, color=ORANGE, lw=1.45, ls='-.', label='Sixth-degree', zorder=2)
    draw_zero_one(ax)
    base_axes(ax, '(h) Sixth-degree\npolynomial', r'Margin $m$', (-0.2, 1.38), (-2, 2), ticks_margin, [0, 0.5, 1])
    h, l = ax.get_legend_handles_labels()
    ax.legend([h[0], h[1]], [l[0], l[1]], loc='upper right', frameon=False,
              handlelength=1.8, handletextpad=0.35, borderaxespad=0.15)

    # Ensure that no axes decorations (titles, tick labels, etc.) are clipped.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axs:
        box = ax.get_tightbbox(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, (ax.get_title(loc='left'), box)

    save(fig, 'figure_loss_functions_overview_4x2_compact')

if __name__ == '__main__':
    main()
