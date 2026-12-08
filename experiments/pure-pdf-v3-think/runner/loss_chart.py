from pathlib import Path
import json
import sys, subprocess

def plot(root):
    try:
        import matplotlib
    except ImportError:
        subprocess.run(['/private/tmp/q38-v2-plots/bin/python',__file__,str(root)],check=True)
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    result=json.loads((root/'result.json').read_text())
    records=sorted((int(k),v) for k,v in result['training_steps'].items())
    x=np.array([k for k,_ in records]);loss=np.array([v['loss'] for _,v in records])
    avg=np.convolve(loss,np.ones(5)/5,'valid')
    fig,(ax,g)=plt.subplots(2,1,figsize=(11,6),sharex=True,gridspec_kw={'height_ratios':[2.5,1]},layout='constrained')
    ax.axhspan(.16,.26,color='#dceee8',label='Selection band 0.16–0.26')
    ax.plot(x,loss,color='#94a5b8',lw=1,label='Step loss');ax.plot(x[4:],avg,color='#126477',lw=2,label='Five-step mean')
    chosen={s['step'] for s in result['selection']}
    for ck in result['checkpoints']:
        step=ck['step'];ax.scatter(step,ck['mean_step_loss'],s=55,marker='D' if step in chosen else 'o',color='#a54625' if step in chosen else '#48586d',zorder=5)
    ax.set_title('Qwen3.8-27B · Pure PDF V3 short-rationale SFT',loc='left');ax.set_ylabel('Training loss')
    ax.legend(loc='upper right',frameon=False)
    g.plot(x,[v['grad_norm'] for _,v in records],color='#76518f',lw=1.2);g.set_ylabel('Gradient norm');g.set_xlabel('Optimizer step · epoch 1 ends at step 39')
    for panel in (ax,g):
        panel.axvline(39,ls='--',lw=.9,color='#586b74');panel.grid(axis='y',alpha=.18);panel.spines[['top','right']].set_visible(False)
    fig.savefig(root/'training-loss.png',dpi=180);plt.close(fig)

if __name__=='__main__':plot(Path(sys.argv[1]))
