"""Figure 7: training observations and all generated QUBO minimizing pairs."""
from fractions import Fraction as F
from collections import Counter
import csv
import numpy as np
from matplotlib.lines import Line2D
from figures.plot_style import ROOT, settings, rows as read_rows, save, plt


def main():
    config = settings()
    spec = config['figures']['figure_07']
    reference = config['reference_penalty']
    alternative = spec['regression_alternative_penalty']
    def read_data(task):
        path = ROOT / config['training']['tasks'][task]['dataset']
        with path.open(newline='', encoding='utf-8') as stream:
            return [(F(r['x']),F(r['y'])) for r in csv.DictReader(stream) if r['split']=='train']
    reg, cls = read_data('regression'), read_data('classification')
    rows = read_rows('training_complete_argmin_sets.csv')
    def optimum(loss, penalty):
        pairs = [(F(r['w_exact']),F(r['b_exact'])) for r in rows
                 if r['design']==spec['encoding'] and r['loss']==loss and r['M']==str(penalty)
                 and r['objective']=='qubo']
        if not pairs:
            raise ValueError(f'No generated minimizers for {loss}, {penalty}')
        return pairs
    mse=optimum('MSE',''); mae=optimum('MAE',reference); bad=optimum('MAE',alternative)
    hinge=optimum('hinge',reference); sh=optimum('squared-hinge',reference)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':9.2,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','legend.fontsize':7.6,'mathtext.fontset':'dejavusans','savefig.facecolor':'white'})
    blue='#0072B2'; orange='#D55E00'; xx=np.linspace(*map(float,spec['curve_interval']),spec['curve_points'])
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.25))
    def line(ax,p,c,ls,label):
        w,b=map(float,p); return ax.plot(xx,w*xx+b,color=c,ls=ls,lw=1.6,label=label,zorder=2)[0]
    def plot_models(ax, groups):
        combined = {}
        for pairs, color, style, label in groups:
            for pair in pairs:
                if pair in combined:
                    combined[pair][2].append(label)
                else:
                    combined[pair] = [color, style, [label]]
        return [line(ax, pair, color, style, ' / '.join(labels))
                for pair,(color,style,labels) in combined.items()]
    def scatter(ax,data,dup_offset,classification=False):
        for (x,y),num in Counter(data).items():
            ax.scatter(float(x),float(y),s=24,marker=('s' if classification and y==1 else 'o'),facecolor='white',edgecolor='black',linewidth=1,zorder=5)
            if num>1: ax.annotate(rf'$\times {num}$',(float(x),float(y)),xytext=dup_offset,textcoords='offset points',fontsize=7.4,zorder=6)
    for ax in axs:
        ax.set_xlim(-1.12,1.12);ax.set_xticks([-1,-.5,0,.5,1]);ax.set_xlabel('Input $x$');ax.tick_params(top=True,right=True,length=3);ax.grid(axis='y',linestyle=':',linewidth=.5,color='#D2D2D2');ax.set_ylim(-1.2,1.65)
    ax=axs[0];ax.set_title('(a)  Regression',loc='left',fontsize=9.5,pad=6);ax.set_ylabel('Target $y$ / prediction $z$');ax.set_yticks([-1,-.5,0,.5,1,1.5])
    reg_handles = plot_models(ax, [(mae, blue, '--', f'MAE optimum ($M={reference}$)'),
                                    (mse, orange, '-', 'MSE optimum'),
                                    (bad, orange, ':', f'MAE ($M={alternative}$)')])
    scatter(ax,reg,(5,-12))
    point=Line2D([0],[0],marker='o',mfc='white',mec='black',ms=4.6,ls='none',label='Training data')
    ax.legend(handles=[point,*reg_handles],loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,ncol=1,handlelength=2.6,borderaxespad=0)
    ax=axs[1];ax.set_title('(b)  Classification',loc='left',fontsize=9.5,pad=6);ax.set_ylabel('Class label $y$ / score $z$');ax.set_yticks([-1,-.5,0,.5,1,1.5]);ax.axhline(0,color='#666666',lw=.9,ls=':')
    cls_handles = plot_models(ax, [(hinge,blue,'--','Hinge optimum'), (sh,orange,'-','Squared-hinge optimum')])
    scatter(ax,cls,(5,6),classification=True)
    seen=set()
    for pairs,c in [(hinge,blue),(sh,orange)]:
        for w,b in pairs:
            if w == 0:
                continue  # constant score has no unique boundary
            boundary = -b/w
            if boundary in seen:
                continue
            seen.add(boundary)
            x0 = float(boundary)
            ax.vlines(x0,-.16,.16,color=c,linestyle='-',lw=1.3,zorder=4)
            near_left = x0 < xx[0] + .12*(xx[-1]-xx[0])
            ax.annotate(rf'$x={boundary}$', (x0,.16 if near_left else -.16),
                        xytext=(3,5) if near_left else (0,-5),textcoords='offset points',
                        ha='left' if near_left else 'center',va='bottom' if near_left else 'top',
                        fontsize=7.6,color=c,zorder=6)
    neg=Line2D([0],[0],marker='o',mfc='white',mec='black',ms=4.6,ls='none',label=r'Training ($y=-1$)')
    pos=Line2D([0],[0],marker='s',mfc='white',mec='black',ms=4.6,ls='none',label=r'Training ($y=+1$)')
    ax.legend(handles=[neg,pos,Line2D([0],[0],color='#666666',ls=':',lw=.9,label='Threshold ($z=0$)'),*cls_handles],loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,handlelength=1.7,columnspacing=.8,handletextpad=.5,borderaxespad=0,fontsize=7.6)
    fig.subplots_adjust(left=.10,right=.985,bottom=.32,top=.91,wspace=.34)
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
    save(fig, 'training_models')

if __name__ == '__main__':
    main()
