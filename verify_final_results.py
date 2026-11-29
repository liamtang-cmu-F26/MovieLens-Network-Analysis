"""Independently check complete saved validation/test exports against raw data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from movielens_network.data import load_movielens
from movielens_network.milestone2_data import build_snapshot, select_target_users, VALIDATION_CUTOFF, TEST_CUTOFF
from movielens_network.milestone2_evaluation import _diffusion_scores, _rank
from movielens_network.milestone2_experiments import METHODS, CONDITIONS, SEEDS, GRID, verify, sha, write_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/milestone2/final'


def main():
    data=load_movielens(ROOT/'ml-1m')
    targets=select_target_users(data.ratings)
    checks=[]
    lock=json.loads((OUT/'validation_lock.json').read_text())
    assert lock['code_sha256']==sha(ROOT/'movielens_network/milestone2_experiments.py')
    for name,cutoff,end,nusers,nlikes in [('validation',VALIDATION_CUTOFF,TEST_CUTOFF,142,3063),('test',TEST_CUTOFF,None,321,13590)]:
        snapshot=build_snapshot(data.ratings,targets,cutoff,end)
        assert len(snapshot.target_users)==nusers and len(snapshot.held_out_positives)==nlikes
        assert not set(snapshot.reference_ratings.user_id)&set(targets)
        assert snapshot.reference_ratings.timestamp.lt(cutoff).all()
        assert snapshot.target_history.timestamp.lt(cutoff).all()
        assert snapshot.held_out_positives.timestamp.ge(cutoff).all()
        if end is not None:
            assert snapshot.held_out_positives.timestamp.lt(end).all()
        rows=pd.read_csv(OUT/name/'per_user.csv',dtype={'history_length':str,'embedding_seed':str},keep_default_na=False)
        assert set(rows.snapshot)=={name} and set(rows.method)==set(METHODS)
        expected_settings={s['name'] for s in GRID} if name=='validation' else {lock['chosen_node2vec']['name']}
        for h in ['1','5','10','full']:
            for c in CONDITIONS:
                group=rows.loc[rows.history_length.eq(h)&rows.exclusion_condition.eq(c)]
                for method in METHODS[:-1]:
                    g=group.loc[group.method.eq(method)]
                    assert len(g)==nusers and set(g.embedding_seed)=={''} and set(g.embedding_setting)=={''}
                n2v=group.loc[group.method.eq('node2vec')]
                assert set(n2v.embedding_setting)==expected_settings
                for setting in expected_settings:
                    for seed in SEEDS:
                        assert len(n2v.loc[n2v.embedding_setting.eq(setting)&n2v.embedding_seed.eq(str(seed))])==nusers
        result=verify(rows,snapshot,ROOT/'outputs/milestone2/validation_per_user.csv' if name=='validation' else None)
        degree=snapshot.positive_edges.groupby('movie_id').size().reindex(snapshot.candidate_movies,fill_value=0).to_numpy()
        full=snapshot.target_history.groupby('user_id').movie_id.apply(set)
        for h,length in [('1',1),('5',5),('10',10),('full',None)]:
            visible=snapshot.visible_history(length)
            seen=visible.groupby('user_id').movie_id.apply(set)
            usable=visible.loc[visible.rating.ge(4)&visible.movie_id.isin(snapshot.positive_edges.movie_id)].groupby('user_id').movie_id.nunique()
            for r in rows.loc[rows.history_length.eq(h)].itertuples():
                count=int(usable.get(r.user_id,0))
                assert r.usable_seed_count==count
                if r.method not in ['popularity','node2vec']:
                    assert (r.fallback_reason=='no_usable_seed')==(count==0)
                if r.method=='node2vec':
                    assert (r.fallback_reason=='no_embedded_seed')==(int(r.embedded_seed_count)==0)
                    assert int(r.embedded_seed_count)<=count
                if r.method=='popularity':
                    mask=seen[r.user_id] if r.exclusion_condition=='visible_only' else full[r.user_id]
                    ids=snapshot.candidate_movies.to_numpy()
                    keep=~np.isin(ids,list(mask))
                    expected=ids[keep][_rank(ids[keep],degree[keep])][:10].tolist()
                    assert json.loads(r.top_10_movie_ids)==expected and r.fallback_reason==''
        # Verify each positive supported seed conserves mass through both
        # reference transition operators using the actual reference matrix.
        ref=snapshot.positive_edges
        users=pd.Index(sorted(ref.user_id.unique()))
        movies=snapshot.candidate_movies
        indices=(users.get_indexer(ref.user_id),movies.get_indexer(ref.movie_id))
        for weights in [np.ones(len(ref)),ref.rating.to_numpy(dtype=float)-3]:
            matrix=sparse.csr_matrix((weights,indices),shape=(len(users),len(movies)))
            dm=np.asarray(matrix.sum(axis=0)).ravel();du=np.asarray(matrix.sum(axis=1)).ravel()
            inv=lambda v:np.divide(1.,v,out=np.zeros_like(v),where=v>0)
            supported=np.flatnonzero(dm>0)
            seed=sparse.csr_matrix((np.ones(len(supported)),(np.zeros(len(supported),dtype=int),supported)),shape=(1,len(movies)))
            score=_diffusion_scores(seed,matrix,inv(dm),inv(du))
            assert np.isclose(score.sum(),seed.sum(),rtol=1e-12)
        metrics=pd.read_csv(OUT/name/'metrics.csv',dtype={'history_length':str,'embedding_seed':str},keep_default_na=False)
        keys=['snapshot','method','history_length','exclusion_condition','embedding_setting','embedding_seed']
        recompute=rows.groupby(keys)[['precision_at_10','recall_at_10']].mean().sort_index()
        saved=metrics.set_index(keys).sort_index()
        assert recompute.index.equals(saved.index)
        assert np.allclose(recompute.to_numpy(),saved[recompute.columns].to_numpy(),atol=1e-12,rtol=0)
        config=json.loads((OUT/name/'experiment_config.json').read_text())
        assert config['per_user_sha256']==sha(OUT/name/'per_user.csv')
        checks.append(dict(result, snapshot=name,extra_checks='all methods/settings/seeds, time separation, raw cohort counts, independent popularity ranks, seed fallback reasons, diffusion resource conservation, aggregate recomputation, output hashes'))
    write_json(OUT/'independent_verification.json',checks)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
