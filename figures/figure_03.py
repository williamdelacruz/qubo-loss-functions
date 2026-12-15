"""Figure 3: exact QUBO energies from the generated fidelity CSV."""
from __future__ import annotations
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figures.plot_style import settings, rows, save
from src.losses import squared_hinge


def main():
    config = settings()
    spec = config['figures']['figure_03']
    penalties = spec['constraint_penalties']
    data = [dict(M=int(r['M']), m=Fraction(r['arg_value']),
                 loss=Fraction(r['encoded_reference_value']), qubo=Fraction(r['min_qubo_energy']))
            for r in rows('individual_fidelity.csv')
            if r['loss']==spec['loss'] and int(r['K'])==spec['binary_precision']
            and r['M'] and int(r['M']) in penalties]
    plt.rcParams.update({
        'font.family':'DejaVu Sans',
        'font.size':8.6,
        'mathtext.fontset':'dejavusans',
        'axes.linewidth':0.8,
        'axes.labelsize':9.4,
        'axes.titlesize':9.2,
        'xtick.labelsize':8.4,
        'ytick.labelsize':8.4,
        'legend.fontsize':8.4,
        'xtick.direction':'in',
        'ytick.direction':'in',
        'xtick.major.size':3.0,
        'ytick.major.size':3.0,
        'savefig.facecolor':'white',
        'pdf.fonttype':42,
        'ps.fonttype':42,
        'svg.fonttype':'none',
    })
    # Full two-column IEEE-like figure (~7.10 x 3.15 in) intended at 100% scale.
    fig, axes = plt.subplots(1, len(penalties), figsize=(7.10,2.75), sharex=True, sharey=True)
    xline = np.linspace(*config["individual_losses"]["encodings"]["margin"]["interval"], spec["curve_points"])
    yline = [squared_hinge(v) for v in xline]
    for i, (ax, M) in enumerate(zip(axes,penalties)):
        rr = sorted((r for r in data if r['M']==M),key=lambda r:r['m'])
        x = [float(r['m']) for r in rr]
        y = [float(r['qubo']) for r in rr]
        ax.plot(xline, yline, color='#0072B2', lw=1.45, ls='-', zorder=2)
        ax.plot(x, y, linestyle='None', marker='o', markersize=5.2,
                markeredgewidth=1.05, markeredgecolor='#D55E00',
                markerfacecolor='white', zorder=4)
        ax.set_xlim(-2.08,2.08)
        ax.set_ylim(-0.20,9.75)
        ax.set_xticks([-2,-1,0,1,2])
        ax.set_yticks([0,3,6,9])
        ax.set_xlabel(r'Margin $m$', labelpad=2.5)
        ax.tick_params(axis='both',which='major',top=True,right=True,
                       labelbottom=True, labelleft=True, length=3.2, width=0.75,
                       pad=3)
        # All four axes spines visible: standard boxed scientific plot.
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color('black')
        ax.grid(axis='y', color='#D2D2D2', linestyle=':', linewidth=0.52, zorder=0)
        ax.text(0.04, 1.035, f'({chr(97+i)})  $M={M}$', transform=ax.transAxes,
                ha='left', va='bottom', fontsize=9.2)
        eps = f"{float(max(abs(r['qubo']-r['loss']) for r in rr)):.12g}"
        ax.text(0.97,0.92,rf'$\varepsilon_{{\mathrm{{SH}}}}^{{\max}}={eps}$',
                transform=ax.transAxes, ha='right', va='top', fontsize=8.8,
                bbox={'boxstyle':'square,pad=0.14','fc':'white','ec':'none'},zorder=6)
    axes[0].set_ylabel('Loss / minimized QUBO energy',labelpad=5)
    handles=[
        Line2D([0],[0],color='#0072B2',lw=1.45,linestyle='-', label='Squared-hinge loss'),
        Line2D([0],[0],linestyle='None', marker='o', markerfacecolor='white',
               markeredgecolor='#D55E00',markeredgewidth=1.05,markersize=5.2,
               label='Minimized QUBO energy (grid points)'),
    ]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(0.5,0.018),
               ncol=2, frameon=False,handlelength=2.3,columnspacing=1.5,
               handletextpad=0.65,borderaxespad=0)
    fig.subplots_adjust(left=0.085,right=0.987,bottom=0.245,top=0.90,wspace=0.18)
    save(fig, 'figure1_squared_hinge_fidelity_K4_color')

if __name__ == '__main__':
    main()
