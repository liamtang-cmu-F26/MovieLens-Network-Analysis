"""Generate publication figures and LaTeX tables from saved experimental CSVs."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
BASE=ROOT/'outputs/milestone2/final'
METHODS=['popularity','item_cosine','binary_diffusion','weighted_seed_diffusion','weighted_transition_diffusion','node2vec']
LABELS=['Popularity','Item cosine','Binary diffusion','Weighted seeds','Weighted transitions','node2vec']
COLORS=['#777777','#0072B2','#009E73','#E69F00','#CC79A7','#D55E00']
H=['1','5','10','full']
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',dpi=220,pad_inches=.035);plt.close(fig)
metrics=pd.read_csv(BASE/'test/metrics.csv',dtype={'history_length':str})
agg=metrics.groupby(['method','history_length','exclusion_condition'])[['precision_at_10','recall_at_10']].mean()
fig,axs=plt.subplots(1,2,figsize=(7.05,2.3),layout='constrained')
for ax,metric,title in zip(axs,['precision_at_10','recall_at_10'],['(a) Precision@10','(b) Recall@10']):
    for m,l,c in zip(METHODS,LABELS,COLORS):
        ax.plot(range(4),[agg.loc[(m,h,'visible_only'),metric]*100 for h in H],marker='o',ms=3,lw=1.2,color=c,label=l)
    ax.set(xticks=range(4),xticklabels=['1','5','10','Full'],xlabel='Visible ratings',ylabel='Macro average (%)',title=title);ax.grid(alpha=.2)
axs[0].legend(ncol=2,loc='upper left',frameon=False)
save(fig,'accuracy')
genres=pd.read_csv(ROOT/'outputs/milestone2/communities/validation/community_genres.csv')
summary=pd.read_csv(ROOT/'outputs/milestone2/communities/validation/community_summary.csv')
selected=['Drama','Comedy','Romance','Action','Thriller','Horror',"Children's",'Sci-Fi']
matrix=genres.pivot(index='community_id',columns='genre',values='fraction_of_community').reindex(index=range(8),columns=selected).fillna(0)*100
fig,axs=plt.subplots(1,2,figsize=(7.05,2.4),gridspec_kw={'width_ratios':[1,1.5]},layout='constrained')
axs[0].bar(range(8),summary.movies,color='#0072B2');axs[0].set(xticks=range(8),xticklabels=[f'C{i}' for i in range(8)],ylabel='Movies',title='(a) Community sizes')
for n,v in enumerate(summary.movies):axs[0].text(n,v+12,str(v),ha='center',fontsize=7)
axs[0].set_ylim(0,940)
im=axs[1].imshow(matrix,vmin=0,vmax=100,cmap='Blues',aspect='auto')
axs[1].set(yticks=range(8),yticklabels=[f'C{i}' for i in range(8)],xticks=range(8),xticklabels=selected,title='(b) Genre prevalence within each community')
axs[1].tick_params(axis='x',rotation=40)
for i in range(8):
 for j in range(8):axs[1].text(j,i,f'{matrix.iloc[i,j]:.0f}',ha='center',va='center',fontsize=6.5,color='white' if matrix.iloc[i,j]>60 else 'black')
fig.colorbar(im,ax=axs[1],fraction=.035,label='% of movies')
save(fig,'communities')
fig,ax=plt.subplots(figsize=(3.4,2.2),layout='constrained')
for i in [0,1,2,5]:
 m=METHODS[i];delta=[(agg.loc[(m,h,'full_pre_cutoff'),'precision_at_10']-agg.loc[(m,h,'visible_only'),'precision_at_10'])*100 for h in H]
 ax.plot(range(4),delta,marker='o',ms=3,color=COLORS[i],label=LABELS[i])
ax.set(xticks=range(4),xticklabels=['1','5','10','Full'],xlabel='Visible ratings',ylabel='Precision change (pp)');ax.axhline(0,color='black',lw=.5);ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False);ax.grid(alpha=.2)
save(fig,'mask_control')
pop=pd.read_csv(BASE/'test/recommendation_popularity.csv',dtype={'history_length':str})
pop=pop.loc[pop.history_length.eq('full')&pop.exclusion_condition.eq('visible_only')].groupby('method')[['catalog_coverage','mean_positive_reference_degree']].mean().reindex(METHODS)
fig,axs=plt.subplots(1,2,figsize=(3.4,2.35),sharey=True,layout='constrained')
short=['Popularity','Cosine','Binary','Seeds','Transitions','node2vec']
axs[0].barh(range(6),pop.catalog_coverage*100,color=COLORS);axs[0].set(yticks=range(6),yticklabels=short,xlabel='Catalog coverage (%)');axs[0].invert_yaxis()
axs[1].barh(range(6),pop.mean_positive_reference_degree,color=COLORS);axs[1].set_xlabel('Mean positive\nreference-user count');axs[1].tick_params(axis='y',left=False)
save(fig,'coverage')
pr=pd.read_csv(BASE/'pruning_ablation/metrics.csv',dtype={'history_length':str})
fig,ax=plt.subplots(figsize=(3.4,2.25),layout='constrained')
for m,l,c,ls in [('full_cosine','No pruning','#0072B2','-'),('support3_only','Support >= 3 only','#009E73','--'),('top20_support3','Support >= 3 + top-20','#D55E00','-.')]:
 vals=pr.loc[pr.method.eq(m)&pr.exclusion_condition.eq('visible_only')].set_index('history_length').reindex(H).precision_at_10*100
 ax.plot(range(4),vals,marker='o',ms=3,color=c,ls=ls,label=l)
ax.set(xticks=range(4),xticklabels=['1','5','10','Full'],xlabel='Visible ratings',ylabel='Precision@10 (%)');ax.legend(frameon=False);ax.grid(alpha=.2)
save(fig,'pruning')
# Emit numeric tables from the exact CSVs rather than transcribing measurements.
rows=[]
for m,l in zip(METHODS,LABELS):
 row=agg.loc[(m,'full','visible_only')];rows.append(f'{l} & {row.precision_at_10*100:.2f} & {row.recall_at_10*100:.2f} '+r'\\')
(HERE/'metrics_rows.tex').write_text('\n'.join(rows)+'\n')
config=json.loads((BASE/'pruning_ablation/verification.json').read_text());rows=[]
for m,l in [('full_cosine','No pruning'),('support3_only','Support $\\geq3$'),('top20_support3','Support + top-20')]:
 row=pr.loc[pr.method.eq(m)&pr.history_length.eq('full')&pr.exclusion_condition.eq('visible_only')].iloc[0]
 g=config['graphs'][m];rows.append(f'{l} & {g["edges"]:,} & {g["active_movies"]:,} & {row.precision_at_10*100:.2f} & {row.recall_at_10*100:.2f} '+r'\\')
(HERE/'pruning_rows.tex').write_text('\n'.join(rows)+'\n')
source=HERE/'team_11_final_report.tex'
if source.exists():
    text=source.read_text()
    for name in ['metrics','pruning']:
        replacement='% BEGIN GENERATED '+name+'\n'+(HERE/(name+'_rows.tex')).read_text()+'% END GENERATED '+name
        text=re.sub('% BEGIN GENERATED '+name+r'.*?% END GENERATED '+name,lambda _:replacement,text,flags=re.S)
    source.write_text(text)
print('Generated five scientific figures and two CSV-derived tables.')
