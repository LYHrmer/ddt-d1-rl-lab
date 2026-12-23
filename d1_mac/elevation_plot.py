"""Plot measured cells from the single-exposure geometry check, including blind spots."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .elevation_check import BASE_Z, DX, DY
from .split_plot import FONT, INK, DIM, mpl, plt


def plot(out):
    scenes = [('up50', '上台阶', '+5 cm'), ('down50', '下台阶', '-5 cm'),
              ('left_only', '单侧台阶', '左 +5 cm   /   右 0 cm'),
              ('asymmetric', '左右不同高', '左 +7 cm   /   右 +3 cm')]
    cmap = LinearSegmentedColormap.from_list('height', ['#534790','#85a2de','#c8e5e6',
                                                          '#50cbb3','#078179','#004742'])
    blank = '#edf1f4'
    cmap.set_bad(blank)
    norm = TwoSlopeNorm(0., vmin=-5., vmax=7.)
    names = {f.name for f in mpl.font_manager.fontManager.ttflist}
    font = next(f for f in FONT if f in names)
    with np.load(out/'perception.npz') as data, mpl.rc_context({'font.family': font,
            'font.weight': 300, 'axes.unicode_minus': False,
            'text.color': INK, 'xtick.color': DIM, 'ytick.color': DIM, 'font.size': 11}):
        fig = plt.figure(figsize=(12, 6.7), dpi=140, facecolor='white')
        fig.text(.065,.927,'D1   /   一帧深度图能看见哪些地形？',fontsize=21,weight=600)
        fig.text(.065,.867,'仿真 D435    ·    车头朝右    ·    灰色为未知区域，彩色为深度图重建的高度',color=DIM,fontsize=12)
        x,y = data['x_m'],data['y_m']
        extent = (x[0]-DX/2, x[-1]+DX/2, y[0]-DY/2, y[-1]+DY/2)
        for i,(key,label,desc) in enumerate(scenes):
            ax = fig.add_axes([.065+.478*(i%2),.565-.323*(i//2),.421,.22])
            z = (data[key+'_height_m'].T+BASE_Z)*100.
            img = ax.imshow(z, extent=extent, origin='lower', interpolation='nearest',
                            aspect='auto', cmap=cmap, norm=norm)
            ax.text(0.,1.08,label,transform=ax.transAxes,weight=600,fontsize=14)
            ax.text(1.,1.08,desc,transform=ax.transAxes,ha='right',color=DIM)
            ax.set_xticks([0.,.6,1.2,1.8,2.4],['0','0.6','1.2','1.8','2.4 m'])
            ax.set_yticks([-.225,.225],['右','左'])
            ax.axvline(0.,lw=.9,color='#718998',ls='--')
            ax.tick_params(length=0,pad=6)
            ax.spines[:].set_visible(False)
        bar = fig.colorbar(img,cax=fig.add_axes([.065,.092,.50,.024]),
                           orientation='horizontal',ticks=[-5,-3,0,3,5,7])
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0,pad=4)
        fig.text(.60,.095,'相对起始地面高度  /  cm',color=INK,fontsize=12)
        fig.text(.60,.049,'沿车头方向的距离从机身中心算起',color=DIM,fontsize=11)
        fig.savefig(out/'scenes.png')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    plot(parser.parse_args().out)
