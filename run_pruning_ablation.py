"""Post-presentation exploratory graph-pruning control with a fixed cosine scorer.

No embedding refit or test-based model selection. Same test cohort, catalog,
histories, positive seed weights, masks, tie rule and fallback as the locked study.
Compares full positive cosine, shared-user threshold only, and the exported
top-20 union graph. Run: python run_pruning_ablation.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from movielens_network.data import load_movielens
from movielens_network.milestone2_data import build_snapshot, select_target_users, TEST_CUTOFF, HISTORY_LENGTHS
from movielens_network.milestone2_evaluation import _rank

ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'outputs/milestone2/final/pruning_ablation';out.mkdir(parents=True,exist_ok=True)
    data=load_movielens(ROOT/'ml-1m')
    snap=build_snapshot(data.ratings,select_target_users(data.ratings),TEST_CUTOFF)
    ids=snap.candidate_movies.to_numpy();lookup={int(x):i for i,x in enumerate(ids)}
    ref=snap.positive_edges;users=pd.Index(np.sort(ref.user_id.unique()))
    B=sparse.csr_matrix((np.ones(len(ref)),(users.get_indexer(ref.user_id),pd.Index(ids).get_indexer(ref.movie_id))),shape=(len(users),len(ids)))
    deg=np.asarray(B.sum(axis=0)).ravel();inv=np.divide(1.,np.sqrt(deg),out=np.zeros_like(deg),where=deg>0)
    norm=B.multiply(inv).tocsr();full=(norm.T@norm).tocsr();full.setdiag(0);full.eliminate_zeros()
    counts=(B.T@B).tocsr();counts.setdiag(0);counts.eliminate_zeros()
    support=full.multiply(counts>=3).tocsr();support.eliminate_zeros()
    edges=pd.read_csv(ROOT/'outputs/milestone2/communities/test/movie_graph_edges.csv')
    r=edges.source.map(lookup).to_numpy();c=edges.target.map(lookup).to_numpy();w=edges.weight.to_numpy()
    pruned=sparse.csr_matrix((np.r_[w,w],(np.r_[r,c],np.r_[c,r])),shape=full.shape)
    graphs={'full_cosine':full,'support3_only':support,'top20_support3':pruned}
    relevant=snap.held_out_positives.groupby('user_id').movie_id.apply(set)
    all_seen=snap.target_history.groupby('user_id').movie_id.apply(set)
    records=[]
    for length in HISTORY_LENGTHS:
        h='full' if length is None else str(length)
        for uid,hist in snap.visible_history(length).groupby('user_id'):
            seeds=[lookup[int(x)] for x in hist.loc[hist.rating.ge(4)].movie_id if int(x) in lookup and deg[lookup[int(x)]]>0]
            scores={name:np.asarray(g[seeds].sum(axis=0)).ravel() for name,g in graphs.items()}
            for condition in ['visible_only','full_pre_cutoff']:
                seen=set(hist.movie_id) if condition=='visible_only' else all_seen[uid]
                ix=np.flatnonzero(~np.isin(ids,list(seen)));candidate=ids[ix]
                pop=candidate[_rank(candidate,deg[ix])][:10]
                for name,score in scores.items():
                    fallback=not seeds or not np.any(score[ix]>0)
                    rec=pop if fallback else candidate[_rank(candidate,score[ix])][:10]
                    hit=len(set(rec)&relevant[uid]);assert len(set(rec))==10 and not set(rec)&seen
                    records.append(dict(user_id=int(uid),method=name,history_length=h,exclusion_condition=condition,top_10_movie_ids=json.dumps([int(x) for x in rec]),hit_count=hit,eligible_relevant_item_count=len(relevant[uid]),precision_at_10=hit/10,recall_at_10=hit/len(relevant[uid]),fallback=bool(fallback)))
    df=pd.DataFrame(records);df.to_csv(out/'per_user.csv',index=False)
    keys=['user_id','history_length','exclusion_condition']
    baseline=pd.read_csv(ROOT/'outputs/milestone2/final/test/per_user.csv',dtype={'history_length':str},keep_default_na=False)
    baseline=baseline.loc[baseline.method.eq('item_cosine')].set_index(keys).sort_index()
    control=df.loc[df.method.eq('full_cosine')].set_index(keys).sort_index()
    assert baseline.index.equals(control.index)
    assert baseline.top_10_movie_ids.equals(control.top_10_movie_ids)
    assert np.allclose(baseline.precision_at_10,control.precision_at_10)
    metrics=df.groupby(['method','history_length','exclusion_condition']).agg(users=('user_id','size'),precision_at_10=('precision_at_10','mean'),recall_at_10=('recall_at_10','mean'),fallback_users=('fallback','sum')).reset_index()
    metrics.to_csv(out/'metrics.csv',index=False)
    intervals=[];rng=np.random.default_rng(755)
    for (h,cond),group in df.groupby(['history_length','exclusion_condition']):
        for metric in ['precision_at_10','recall_at_10']:
            pivot=group.pivot(index='user_id',columns='method',values=metric)
            sample=rng.integers(0,len(pivot),size=(10000,len(pivot)))
            for a,b in [('support3_only','full_cosine'),('top20_support3','support3_only'),('top20_support3','full_cosine')]:
                delta=(pivot[a]-pivot[b]).to_numpy()*100;lo,hi=np.quantile(delta[sample].mean(axis=1),[.025,.975])
                intervals.append(dict(first=a,second=b,history_length=h,exclusion_condition=cond,metric=metric,difference_pp=delta.mean(),ci_low_pp=lo,ci_high_pp=hi))
    pd.DataFrame(intervals).to_csv(out/'paired_differences.csv',index=False)
    for name,g in graphs.items():
        sub=df.loc[df.method.eq(name)&df.history_length.eq('full')].set_index(['user_id','exclusion_condition'])
        assert sub.xs('visible_only',level=1).top_10_movie_ids.equals(sub.xs('full_pre_cutoff',level=1).top_10_movie_ids)
    config=dict(exploratory=True,trigger='Final presentation feedback; computed after the locked test was inspected',scorer='unchanged sum of binary-positive seed cosine rows',graphs={k:dict(edges=int(g.nnz//2),active_movies=int((np.asarray(g.sum(axis=0)).ravel()>0).sum())) for k,g in graphs.items()},users=len(snap.target_users),catalog=len(ids),all_histories_and_both_masks=True,full_cosine_exactly_reproduces_saved_rankings=True,full_history_masks_identical=True,bootstrap_resamples=10000,bootstrap_seed=755,limitations='Graph support ablation for cosine scoring; not an unpruned node2vec refit and not a causal decomposition of embedding error.')
    (out/'verification.json').write_text(json.dumps(config,indent=2))
    print(json.dumps(config,indent=2));print(metrics.loc[metrics.history_length.eq('full')&metrics.exclusion_condition.eq('visible_only')].to_string(index=False))

if __name__=='__main__': main()
