"""Analyze saved expanded results and create scientific figures without refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/milestone2/final'
FIG = OUT / 'figures'
LABELS = {'popularity':'Popularity','item_cosine':'Item cosine','binary_diffusion':'Binary diffusion',
          'weighted_seed_diffusion':'Weighted seeds','weighted_transition_diffusion':'Weighted transitions','node2vec':'node2vec'}
COLORS = dict(zip(LABELS,['#777777','#067A80','#4488BC','#DD9D24','#AD5086','#DF613B']))
HISTORIES = ['1','5','10','full']


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','savefig.facecolor':'white'})
    lock = json.loads((OUT/'validation_lock.json').read_text())
    setting = lock['chosen_node2vec']['name']
    data = {}
    for name in ['validation','test']:
        m = pd.read_csv(OUT/name/'metrics.csv',dtype={'history_length':str},keep_default_na=False)
        m = m.loc[m.method.ne('node2vec') | m.embedding_setting.eq(setting)]
        # Average seed-level macro metrics for plots; do not pool seeds as extra users.
        mean = m.groupby(['method','history_length','exclusion_condition'])[['precision_at_10','recall_at_10','fallback_users']].mean().reset_index()
        data[name] = mean
        per_user=pd.read_csv(OUT/name/'per_user.csv',dtype={'history_length':str,'embedding_seed':str},keep_default_na=False)
        per_user['seed_availability']=np.where(per_user.usable_seed_count.gt(0),'usable_reference_seed','no_usable_reference_seed')
        per_user.groupby(['snapshot','method','history_length','exclusion_condition','embedding_setting','embedding_seed','seed_availability']).agg(
            users=('user_id','size'),precision_at_10=('precision_at_10','mean'),recall_at_10=('recall_at_10','mean'),
            fallback_users=('fallback_reason',lambda s:s.ne('').sum())).reset_index().to_csv(OUT/name/'seed_availability_subgroups.csv',index=False)
        fig,axes = plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for ax,metric,title in zip(axes,['precision_at_10','recall_at_10'],['Precision@10','Recall@10']):
            for method in LABELS:
                g=mean.loc[mean.method.eq(method)&mean.exclusion_condition.eq('visible_only')].set_index('history_length').reindex(HISTORIES)
                ax.plot(range(4),100*g[metric],marker='o',label=LABELS[method],color=COLORS[method])
            ax.set(xticks=range(4),xticklabels=['1','5','10','Full'],xlabel='Visible ratings (same users and labels)',ylabel=title+' (%)',ylim=(0,None))
            ax.grid(axis='y',alpha=.2)
        axes[1].legend(fontsize=10)
        fig.suptitle(f'{name.title()}: six methods under visible-only exclusion\nnode2vec is the mean of three embedding seeds')
        fig.savefig(FIG/f'{name}_accuracy.png',dpi=200,bbox_inches='tight',pad_inches=.15);plt.close(fig)
    m = data['test']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for method in LABELS:
        a=m.loc[m.method.eq(method)&m.exclusion_condition.eq('full_pre_cutoff')].set_index('history_length').reindex(HISTORIES)
        b=m.loc[m.method.eq(method)&m.exclusion_condition.eq('visible_only')].set_index('history_length').reindex(HISTORIES)
        axes[0].plot(range(4),100*(a.precision_at_10-b.precision_at_10),marker='o',label=LABELS[method],color=COLORS[method])
        axes[1].plot(range(4),b.fallback_users/321*100,marker='o',label=LABELS[method],color=COLORS[method])
    for ax in axes:
        ax.set(xticks=range(4),xticklabels=['1','5','10','Full'],xlabel='Visible ratings');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Precision change from full masking (pp)')
    axes[0].axhline(0,color='black',linewidth=.7)
    axes[1].set_ylabel('Users receiving popularity fallback (%)');axes[1].legend(fontsize=10)
    fig.suptitle('Final test: exclusion control and seed availability')
    fig.savefig(FIG/'test_control_and_fallback.png',dpi=200,bbox_inches='tight',pad_inches=.15);plt.close(fig)
    paired=pd.read_csv(OUT/'test/paired_differences.csv',dtype={'history_length':str},keep_default_na=False)
    p=paired.loc[paired.comparison.eq('method')&paired.history_length.eq('full')&paired.exclusion_condition.eq('visible_only')&paired.metric.eq('precision_at_10')]
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for i,row in enumerate(p.itertuples()):
        ax.errorbar(row.difference_pp,i,xerr=[[max(0,row.difference_pp-row.ci_low_pp)],[max(0,row.ci_high_pp-row.difference_pp)]],fmt='o',color=COLORS[row.first],capsize=4)
    ax.set(yticks=range(len(p)),yticklabels=[f'{LABELS[r.first]} − {LABELS[r.second]}' for r in p.itertuples()],xlabel='Paired Precision@10 difference (percentage points)')
    fig.suptitle('Final test, full history\n95% paired-user bootstrap intervals',fontsize=14)
    ax.axvline(0,color='black',linewidth=.8);ax.grid(axis='x',alpha=.2)
    fig.savefig(FIG/'test_paired_differences.png',dpi=200,bbox_inches='tight',pad_inches=.15);plt.close(fig)
    popularity=pd.read_csv(OUT/'test/recommendation_popularity.csv',dtype={'history_length':str})
    popularity_columns=['recommendation_slots','unique_recommended_movies','catalog_coverage','mean_positive_reference_degree']
    # Compute coverage within each saved seed run, then average those coverages.
    full=popularity.loc[popularity.history_length.eq('full')&popularity.exclusion_condition.eq('visible_only')].groupby('method')[popularity_columns].mean().reindex(LABELS)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    x=np.arange(6)
    axes[0].bar(x,full.catalog_coverage*100,color=list(COLORS.values()))
    axes[1].bar(x,full.mean_positive_reference_degree,color=list(COLORS.values()))
    for ax in axes:
        ax.set_xticks(x,list(LABELS.values()),rotation=25,ha='right');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Catalog coverage (%)');axes[1].set_ylabel('Mean positive reference degree')
    fig.suptitle('Final test, full history: discovery breadth and popularity of recommendations')
    fig.savefig(FIG/'test_coverage_popularity.png',dpi=200,bbox_inches='tight',pad_inches=.15);plt.close(fig)
    payload=dict(labels=LABELS,colors=COLORS,setting=setting,histories=HISTORIES,
        validation=data['validation'].to_dict('records'),test=data['test'].to_dict('records'),
        paired=p.to_dict('records'),popularity=full.reset_index().to_dict('records'),
        test_config=json.loads((OUT/'test/experiment_config.json').read_text()),
        lock=lock)
    (OUT/'presentation_data.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    print(p.to_string(index=False))
    print(m.loc[m.exclusion_condition.eq('visible_only')].to_string(index=False))
    print('Figures:',FIG)


if __name__=='__main__':
    main()
