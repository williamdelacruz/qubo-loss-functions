"""Figure 6: coefficient dynamic ranges from generated resource profiles."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE='#0072B2';ORANGE='#D55E00';GREEN='#21866A';PURPLE='#8064A2';

def get(rows,loss,K,M='',y=''):
    return next(r for r in rows if r['loss']==loss and int(r['K'])==K and r['M']==str(M) and r['label']==str(y))

def axfmt(ax,xlabel,ylabel,xticks=None):
    ax.set_xlabel(xlabel,fontsize=9); ax.set_ylabel(ylabel,fontsize=9)
    if xticks is not None: ax.set_xticks(xticks)
    ax.grid(axis='y',lw=.58,ls=':',color='#D1D4D7'); ax.set_axisbelow(True)
    ax.tick_params(labelsize=8,width=.75,length=3.2,direction='in',top=True,right=True)
    for x in ax.spines.values():
        x.set_linewidth(.85); x.set_color('#303438')

from figures.plot_style import settings, rows as read_rows, save

def main():
    config = settings()
    rows = read_rows('individual_resources.csv')
    ks = config['individual_losses']['binary_precisions']
    penalties = config['constraint_penalties']
    reference = config['reference_penalty']
    comparison_k = config['figures']['figure_06']['penalty_comparison_precision']
    if any(get(rows,'MSE',k)['ratio_exact'] != get(rows,'BCE',k,y=0)['ratio_exact'] for k in ks):
        raise ValueError('Grouped MSE/BCE profiles differ')
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'})
    series=[('MSE / BCE ($y=0$)','MSE','', '',BLUE,'s','-'),
            (f'MAE ($M={reference}$)','MAE',reference,'',GREEN,'o','-'),
            (f'Hinge ($M={reference}$)','hinge',reference,'',ORANGE,'^','--'),
            (f'Squared-hinge ($M={reference}$)','squared-hinge',reference,'',PURPLE,'D','-.'),
            ('$q$-loss','q-loss','','','#B48A35','h',':'),
            ('BCE ($y=1$)','BCE','',1,'#656565','x','-.'),
            ('Cubic','cubic','','','#BA5977','v','--'),
            ('Sixth-degree','sixth-degree','','','#3C91A6','*','-')]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.05),sharey=True)
    ax=axes[0]
    for label,loss,M,y,col,mk,ls in series:
        r=[get(rows,loss,K,M,y) for K in ks]
        ax.plot(ks,[float(x['log2_ratio']) for x in r],label=label,color=col,lw=1.2,marker=mk,ms=5,ls=ls)
    ax.set_title('(a) Binary precision',loc='left',fontsize=9)
    axfmt(ax,r'Binary precision $K$',r'$B_Q=\log_2 R_Q$ (bits)',ks); ax.set_xlim(min(ks)-.2,max(ks)+.2)
    ax=axes[1]
    for label,loss,c,m,ls in [('MAE','MAE',GREEN,'o','-'),('Hinge','hinge',ORANGE,'^','--'),('Squared-hinge','squared-hinge',PURPLE,'D','-.')]:
        rr=[get(rows,loss,comparison_k,M,'') for M in penalties]
        ax.plot(penalties,[float(x['log2_ratio']) for x in rr],label=label,lw=1.3,c=c,marker=m,ms=5,ls=ls)
    ax.set_title('(b) Penalty sensitivity',loc='left',fontsize=9)
    axfmt(ax,rf'Penalty $M$ at $K={comparison_k}$','',penalties); ax.set_xlim(min(penalties)-6,max(penalties)+6)
    axes[0].set_ylim(3,15.5)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,fontsize=7.1,columnspacing=.75,handlelength=2)
    fig.subplots_adjust(left=.08,right=.985,top=.9,bottom=.26,wspace=.2)
    save(fig, 'figure_dynamic_range_coefficients')

if __name__ == '__main__':
    main()
