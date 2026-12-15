"""Figure 4: visualization mesh, distinct from the experimental binary grids."""
import numpy as np
from figures.plot_style import settings, coefficients, save, plt
from src.losses import polynomial, zero_one
from matplotlib.lines import Line2D

def main():
    config = settings()
    margins = np.linspace(*config['polynomial_calibration']['margin_interval'], config['figures']['figure_04']['margin_points'])
    c = coefficients()
    ell3, ell6 = (polynomial(margins, tuple(map(float, c[p]))) for p in (3, 6))
    ell01 = np.array([zero_one(m) for m in margins])
    err3, err6 = np.abs(ell3-ell01), np.abs(ell6-ell01)
    plt.rcParams.update({
        'font.family':'DejaVu Sans',
        'font.size':8.6,
        'mathtext.fontset':'dejavusans',
        'axes.linewidth':0.8,
        'axes.labelsize':9.4,
        'xtick.labelsize':8.4,
        'ytick.labelsize':8.4,
        'legend.fontsize':8.3,
        'xtick.direction':'in',
        'ytick.direction':'in',
        'xtick.major.size':3.0,
        'ytick.major.size':3.0,
        'savefig.facecolor':'white',
        'pdf.fonttype':42,
        'ps.fonttype':42,
        'svg.fonttype':'none',
    })
    # Use the same two-column width and typography as Figure 1.
    fig,axs=plt.subplots(1,2,figsize=(7.10,2.75),sharex=True)
    fig.patch.set_facecolor('white')
    black='black'
    charcoal='#D55E00'
    blue='#0072B2'
    # Reference 0-1 step with mathematically correct m=0 membership.
    ax=axs[0]
    ax.plot([-2.0,0.0],[1.0,1.0],ls='-',color=black,lw=1.95,zorder=2)
    ax.plot([0.0,2.0],[0.0,0.0],ls='-',color=black,lw=1.95,zorder=2)
    ax.plot([0.0],[1.0],marker='o',mec=black,mfc=black,ms=4.2,zorder=7,ls='None')
    ax.plot([0.0],[0.0],marker='o',mec=black,mfc='white',mew=1.2,ms=4.2,zorder=7,ls='None')
    ax.plot(margins,ell3,ls='--',color=blue,lw=1.50,dashes=(5.0,2.8),zorder=3)
    ax.plot(margins,ell6,ls='-.',color=charcoal,lw=1.55,dashes=(6.8,2.0,1.4,2.0),zorder=4)
    ax.set_ylim(-0.22,1.30)
    ax.set_yticks([0,0.5,1.0])
    ax.set_ylabel('Loss value',labelpad=5)
    ax.text(0.03,1.035,'(a)  Loss functions',transform=ax.transAxes,
            ha='left',va='bottom',fontsize=9.2)
    # Error = absolute polynomial-to-reference difference; split at jump.
    ax=axs[1]
    left=(margins<=0.)
    right=(margins>0.)
    # Exactly two disconnected branches per curve; no fake line through m=0.
    ax.plot(margins[left],err3[left],ls='--',color=blue,lw=1.50,dashes=(5.0,2.8),zorder=3)
    ax.plot(margins[right],err3[right],ls='--',color=blue,lw=1.50,dashes=(5.0,2.8),zorder=3)
    ax.plot(margins[left],err6[left],ls='-.',color=charcoal,lw=1.55,dashes=(6.8,2.0,1.4,2.0),zorder=4)
    ax.plot(margins[right],err6[right],ls='-.',color=charcoal,lw=1.55,dashes=(6.8,2.0,1.4,2.0),zorder=4)
    ax.set_ylim(-0.015,0.595)
    ax.set_yticks([0,0.2,0.4])
    ax.set_ylabel('Absolute approximation error',labelpad=5)
    ax.text(0.03,1.035,'(b)  Pointwise approximation error',transform=ax.transAxes,
            ha='left',va='bottom',fontsize=9.2)
    for ax in axs:
        ax.set_xlim(-2.075,2.075)
        ax.set_xticks([-2,-1,0,1,2])
        ax.set_xlabel(r'Margin $m$',labelpad=2.5)
        ax.tick_params(axis='both',which='major',top=True,right=True,
                       labelbottom=True,length=3.2,width=0.75,pad=3)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color('black')
        ax.grid(axis='y',color='#D2D2D2',linestyle=':',linewidth=0.52,zorder=0)
    handles=[
      Line2D([0],[0],color=black,lw=1.95,ls='-',label='0–1 loss'),
      Line2D([0],[0],color=blue,lw=1.50,ls='--',dashes=(5.0,2.8),label=r'Cubic ($p=3$)'),
      Line2D([0],[0],color=charcoal,lw=1.55,ls='-.',dashes=(6.8,2.0,1.4,2.0),label=r'Sixth-degree ($p=6$)'),
    ]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(0.50,0.018),
               ncol=3,frameon=False,handlelength=2.9,columnspacing=2.5,
               handletextpad=0.75,borderaxespad=0)
    fig.subplots_adjust(left=0.085,right=0.984,bottom=0.245,top=0.90,wspace=0.26)
    save(fig, 'figure2_polynomial_vs_zero_one_color')

if __name__ == '__main__':
    main()
