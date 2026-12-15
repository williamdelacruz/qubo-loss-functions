"""Figure 5: resource profiles read from generated CSV, grouped by common resource profiles."""
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from figures.plot_style import settings, rows, save
NAME = 'figure_logical_resource_trends_K456'
WIDTH, HEIGHT = 514.8, 250.56  # canvas dimensions in PDF points
SERIES = [
    ('MSE / BCE', 'MSE', '#5F7483', 's', '-', 1.50, 5.35),
    ('MAE / squared-hinge', 'MAE', '#4E8069', 'o', '-', 1.50, 5.35),
    ('Hinge', 'hinge', '#BA6A5F', '^', '--', 1.55, 5.35),
    (r'$q$-loss', 'q-loss', '#BD913F', 'D', '-.', 1.55, 5.35),
    ('Cubic', 'cubic', '#9678A7', 'v', ':', 1.85, 5.35),
    ('Sixth-degree', 'sixth-degree', '#358F9A', '*', '-', 1.60, 8.20),
]


def main():
    K_VALUES = settings()['individual_losses']['binary_precisions']
    values = {}
    for r in rows('individual_resources.csv'):
        key = r['loss'], int(r['K'])
        triple = (int(r['bits']), int(r['interactions']), Fraction(r['density_exact']))
        if key in values and values[key] != triple:
            raise ValueError('Structural profiles differ across penalty or label; grouped figure needs review')
        values[key] = triple
    for k in K_VALUES:
        if values['MSE', k] != values['BCE', k] or values['MAE', k] != values['squared-hinge', k]:
            raise ValueError('Grouped structural profiles differ')
        if any(values[loss,k][2] != 1 for loss in ('MSE','MAE','hinge','squared-hinge','q-loss','BCE')):
            raise ValueError('Non-quadratized graph is not complete; grouped figure needs review')
    trim = 12  # vertical trim, in PDF points
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8,
        'pdf.fonttype':42, 'ps.fonttype':42, 'mathtext.fontset':'dejavusans',
        'axes.linewidth':.86, 'axes.labelsize':8.4, 'axes.titlesize':9.3,
        'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8,
        'xtick.direction':'in','ytick.direction':'in',
        'savefig.facecolor':'white'})
    height = HEIGHT - trim
    fig = plt.figure(figsize=(WIDTH/72,height/72))
    fields = [('(a) Logical bits', 'Total logical bits', (0,26.7), [0,5,10,15,20,25]),
              ('(b) Quadratic interactions', 'Quadratic interactions', (0,183), [0,40,80,120,160]),
              ('(c) Graph density', r'Graph density $\rho$', (.22,1.08), [.3,.5,.7,.9,1.0])]
    axes=[]; handles=[]; nonpoly=None
    for i,(title,ylabel,ylim,yticks) in enumerate(fields):
        ax=fig.add_axes([(37.0656+i*172.6023105121)/WIDTH,(76.4208-trim)/height,127.3817789757/WIDTH,145.07424/height]); axes.append(ax)
        ax.set_xlim(min(K_VALUES)-.14,max(K_VALUES)+.14); ax.set_ylim(*ylim); ax.set_xticks(K_VALUES); ax.set_yticks(yticks)
        ax.set_title(title,loc='left',pad=8,fontsize=9.3)
        ax.set_xlabel(r'Binary precision $K$',labelpad=5,fontsize=8.4)
        ax.set_ylabel(ylabel,labelpad=5,fontsize=8.45)
        ax.tick_params(axis='both',top=True,right=True,direction='in',length=3.5,width=.75,pad=3)
        ax.set_axisbelow(True); ax.grid(axis='y',color='#D5D8DA',linewidth=.65,linestyle='-')
        for spine in ax.spines.values(): spine.set_color('#303438'); spine.set_linewidth(.86)
        if i==2:
            nonpoly,=ax.plot(K_VALUES,[float(values["MSE",k][2]) for k in K_VALUES],color='#62676B',linestyle='--',marker='x',markersize=5.2,markeredgewidth=.95,linewidth=1.5,label=r'No quadratization ($\rho=1$)')
        for label,loss,color,marker,ls,lw,ms in (SERIES if i<2 else SERIES[-2:]):
            y=[float(values[loss,k][i]) for k in K_VALUES]
            # Plot densities rounded to 3 decimals.
            # Keep the exact fractions for validation; round only the plotted density.
            if i==2: y=[round(v,3) for v in y]
            line,=ax.plot(K_VALUES,y,color=color,marker=marker,linestyle=ls,linewidth=lw,markersize=ms if i<2 else (5.5 if marker=='v' else 8.6),markerfacecolor=color,markeredgecolor='#34383B',markeredgewidth=.55,label=label)
            if i==0: handles.append(line)
    # Set legend entries, marker sizes, and placement.
    from matplotlib.lines import Line2D
    legend_handles=[Line2D([],[],color=c,marker=m,linestyle=ls,linewidth=lw,markersize=8 if m=='*' else 5,markerfacecolor=c,markeredgecolor='#34383B',markeredgewidth=.55,label=l) for l,_,c,m,ls,lw,_ in SERIES]
    legend_handles.append(Line2D([],[],color='#62676B',linestyle='--',marker='x',markersize=5,markeredgewidth=1,linewidth=1.5,label=r'No quadratization ($\rho=1$)'))
    fig.legend(handles=legend_handles,loc='lower center',bbox_to_anchor=(.53,(12.026875-trim)/height),ncol=4,frameon=False,fontsize=8,handlelength=2.35,handletextpad=.55,columnspacing=1.35,labelspacing=.8,borderaxespad=0,borderpad=.4)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    # Ensure the legend and axis labels remain inside the output canvas.
    for artist in [*fig.legends,*[a.get_tightbbox(renderer) for a in axes]]:
        bb=artist.get_window_extent(renderer) if hasattr(artist,'get_window_extent') else artist
        assert bb.x0>=-1 and bb.y0>=-1 and bb.x1<=fig.bbox.x1+1 and bb.y1<=fig.bbox.y1+1, bb
    save(fig, NAME)

if __name__ == '__main__':
    main()
