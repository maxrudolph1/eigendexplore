import csv,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('scores.csv')))
names={'joint_absolute':'Vanilla PPO','eigendexplore':'EigenDExplore PPO','mlp-p1-e1-lr1e-4':'Original DPPO','mlp-direct20-paired':'Direct, 20 steps','mlp-direct4-paired':'Direct, 4 steps','mlp-joint3-extra':'Normalized, σ = 0.3','mlp-soft-motion':'Smooth, σ = 1','mlp-actuator-motion':'Predict 1, execute 1','mlp-p2k1-chunks':'Predict 2, execute 1','mlp-p2k2-chunks':'Predict 2, execute 2'}
fig,axes=plt.subplots(1,3,figsize=(11,5.8))
fig.subplots_adjust(left=.214,right=.96,top=.79,bottom=.16,wspace=.22)
for j,(ax,key,title) in enumerate(zip(axes,['success_rate','mean_episodic_return','within_episode_std'],['Success (%)','Episode return','Command variability'])):
 ax.set_title(title,loc='left',fontsize=11,weight='bold',pad=11)
 for i,name in enumerate(names):
  color='#0d786e' if i<2 else '#395eab' if i>=7 else '#69778a'
  vals=[float(r[key])*(100 if not j else 1) for r in rows if r['policy']==name]
  assert len(vals)==5
  x=statistics.mean(vals)
  ax.scatter(vals,[i+(k-2)*.08 for k in range(5)],s=19,color=color,alpha=.45,lw=0)
  ax.scatter([x],[i],s=43,marker='D',color=color,edgecolor='white',lw=.6,zorder=4)
  ax.text(1.01,i,format(x,['.3f','.1f','.3f'][j]),transform=ax.get_yaxis_transform(),va='center',fontsize=9,color=color)
 ax.set_yticks(range(10));ax.set_yticklabels(list(names.values()) if j==0 else [])
 ax.set_ylim(9.5,-.5);ax.set_xlim(left=-.035 if j!=1 else 0)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#e1e7ef')
 ax.tick_params(length=0,pad=5)
 for s in ax.spines.values():s.set_visible(False)
 for y in (1.5,6.5):ax.axhline(y,lw=1,color='#cdd5de')
fig.text(.04,.92,'DeXtreme cube reorientation at 98.3M environment steps',weight='bold',fontsize=16)
fig.text(.04,.864,'Dots show 1,024 episodes per evaluation seed. Diamonds show the mean across five seeds for one checkpoint.',fontsize=10)
fig.text(.04,.04,'Command variability is the mean within-episode standard deviation of normalized joint targets. All DPPO policies use an MLP.',fontsize=9)
fig.savefig('comparison.png',dpi=160)
