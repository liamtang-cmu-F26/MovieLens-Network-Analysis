"""Expanded, leakage-controlled recommendation experiments for the final project.

Validation selects one node2vec setting; test refuses to run without the saved
lock. Embeddings never use target histories, genres, communities or labels.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy import sparse

from .milestone2_data import HISTORY_LENGTHS, SPLIT_SEED, VALIDATION_CUTOFF, TEST_CUTOFF
from .milestone2_evaluation import _diffusion_scores, _rank

METHODS = ('popularity', 'item_cosine', 'binary_diffusion',
           'weighted_seed_diffusion', 'weighted_transition_diffusion', 'node2vec')
CONDITIONS = ('visible_only', 'full_pre_cutoff')
SEEDS = (755, 756, 757)
# A small predeclared grid tests unbiased, outward- and inward-biased walks.
GRID = ({'name': 'unbiased', 'p': 1., 'q': 1.},
        {'name': 'outward', 'p': 1., 'q': .5},
        {'name': 'inward', 'p': 1., 'q': 2.})
WALK_CONFIG = dict(dimensions=32, walk_length=40, num_walks=10,
                   window=5, epochs=5, workers=1, negative=5)


def sha(path):
    """Hash text canonically so Git's Windows CRLF conversion is harmless."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def embeddings(graph_dir: Path, setting: dict, seed: int, cache: Path):
    """Weighted second-order node2vec walks and deterministic skip-gram fitting.

    For previous t, current v, candidate x, transition mass is w(v,x)
    times 1/p (x=t), 1 (x adjacent to t), or 1/q (otherwise).
    Isolates are explicitly omitted. Cached vectors carry graph/config hashes.
    """
    from gensim.models import Word2Vec
    nodes = pd.read_csv(graph_dir / 'movie_graph_nodes.csv')
    edges = pd.read_csv(graph_dir / 'movie_graph_edges.csv')
    signature = dict(setting=setting, seed=seed, **WALK_CONFIG,
                     edges_sha256=sha(graph_dir / 'movie_graph_edges.csv'),
                     nodes_sha256=sha(graph_dir / 'movie_graph_nodes.csv'),
                     gensim_version=version('gensim'), implementation='weighted_node2vec_v1')
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{setting['name']}_{seed}"
    if target.with_suffix('.json').exists() and json.loads(target.with_suffix('.json').read_text()) == signature:
        saved = np.load(target.with_suffix('.npz'))
        return saved['ids'], saved['vectors']
    adjacency = {int(x): {} for x in nodes.movie_id}
    for e in edges.itertuples():
        adjacency[int(e.source)][int(e.target)] = float(e.weight)
        adjacency[int(e.target)][int(e.source)] = float(e.weight)
    active = sorted(x for x in adjacency if adjacency[x])
    neighbors = {x: np.array(sorted(adjacency[x]), dtype=np.int64) for x in active}
    cdfs = {}
    for v in active:
        nb = neighbors[v]
        weights = np.array([adjacency[v][int(x)] for x in nb])
        cdfs[(None, v)] = np.cumsum(weights / weights.sum())
        for t in nb:
            bias = np.array([1 / setting['p'] if x == t else
                             1. if x in adjacency[int(t)] else 1 / setting['q'] for x in nb])
            mass = weights * bias
            cdfs[(int(t), v)] = np.cumsum(mass / mass.sum())
    rng = np.random.default_rng(seed)
    walks = []
    for _ in range(WALK_CONFIG['num_walks']):
        for start in rng.permutation(active):
            walk = [int(start)]
            for step in range(1, WALK_CONFIG['walk_length']):
                v = walk[-1]
                t = walk[-2] if step > 1 else None
                index = min(np.searchsorted(cdfs[(t, v)], rng.random()), len(neighbors[v]) - 1)
                walk.append(int(neighbors[v][index]))
            walks.append([str(x) for x in walk])
    # Stable hashing plus one worker avoids dependence on process hash salt.
    model = Word2Vec(walks, vector_size=WALK_CONFIG['dimensions'],
                     window=WALK_CONFIG['window'], min_count=1, sg=1,
                     workers=1, seed=seed, epochs=WALK_CONFIG['epochs'],
                     negative=WALK_CONFIG['negative'], sorted_vocab=1,
                     hashfxn=lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'little'))
    ids = np.asarray(active, dtype=np.int64)
    vectors = np.stack([model.wv[str(x)] for x in active]).astype(float)
    norms = np.linalg.norm(vectors, axis=1)
    usable = np.isfinite(vectors).all(axis=1) & (norms > 0)
    ids, vectors = ids[usable], vectors[usable] / norms[usable, None]
    np.savez_compressed(target.with_suffix('.npz'), ids=ids, vectors=vectors)
    write_json(target.with_suffix('.json'), signature)
    print(f"Fitted {setting['name']}, seed {seed}: {len(ids)} embedded movies", flush=True)
    return ids, vectors


def evaluate(snapshot, name: str, graph_dir: Path, settings, cache: Path):
    """Reuse fitted scorers across both masks and all four visible histories."""
    candidates = snapshot.candidate_movies.to_numpy(dtype=np.int64)
    lookup = {int(x): i for i, x in enumerate(candidates)}
    ref = snapshot.positive_edges
    users = np.sort(ref.user_id.unique())
    B = sparse.csr_matrix((np.ones(len(ref)),
        (pd.Index(users).get_indexer(ref.user_id), pd.Index(candidates).get_indexer(ref.movie_id))),
        shape=(len(users), len(candidates)))
    W = B.copy()
    W = sparse.csr_matrix(((ref.rating.to_numpy(dtype=float) - 3),
        (pd.Index(users).get_indexer(ref.user_id), pd.Index(candidates).get_indexer(ref.movie_id))), shape=B.shape)
    inverse = lambda x: np.divide(1., x, out=np.zeros_like(x, dtype=float), where=x > 0)
    degree = np.asarray(B.sum(axis=0)).ravel()
    inv_m, inv_u = inverse(degree), inverse(np.asarray(B.sum(axis=1)).ravel())
    inv_wm = inverse(np.asarray(W.sum(axis=0)).ravel())
    inv_wu = inverse(np.asarray(W.sum(axis=1)).ravel())
    normalized = B.multiply(np.sqrt(inv_m)).tocsr()
    cosine = (normalized.T @ normalized).tocsr()
    targets = snapshot.target_users.to_numpy(dtype=np.int64)
    target_rows = {int(x): i for i, x in enumerate(targets)}
    relevant = snapshot.held_out_positives.groupby('user_id').movie_id.apply(set)
    full_seen = snapshot.target_history.groupby('user_id').movie_id.apply(set)
    fitted = {}
    for setting in settings:
        for seed in SEEDS:
            ids, vec = embeddings(graph_dir, setting, seed, cache)
            E = np.zeros((len(candidates), WALK_CONFIG['dimensions']))
            available = np.zeros(len(candidates), dtype=bool)
            cols = np.array([lookup[int(x)] for x in ids])
            E[cols], available[cols] = vec, True
            fitted[(setting['name'], seed)] = (E, available)
    records = []
    for length in HISTORY_LENGTHS:
        hname = 'full' if length is None else str(length)
        visible = snapshot.visible_history(length)
        histories = {int(u): g for u, g in visible.groupby('user_id')}
        pos = visible.loc[visible.rating.ge(4) & visible.movie_id.isin(candidates)]
        rr = pos.user_id.map(target_rows).to_numpy(dtype=int)
        cc = pos.movie_id.map(lookup).to_numpy(dtype=int)
        S = sparse.csr_matrix((np.ones(len(pos)), (rr, cc)), shape=(len(targets), len(candidates)))
        Z = sparse.csr_matrix((pos.rating.to_numpy(dtype=float) - 3, (rr, cc)), shape=S.shape)
        # Candidate movies with zero reference-positive degree are not usable seeds.
        S = S.multiply(degree > 0).tocsr()
        Z = Z.multiply(degree > 0).tocsr()
        seed_count = np.asarray((S > 0).sum(axis=1)).ravel()
        scoring = {
            ('item_cosine', '', ''): (S @ cosine).toarray(),
            ('binary_diffusion', '', ''): _diffusion_scores(S, B, inv_m, inv_u).toarray(),
            ('weighted_seed_diffusion', '', ''): _diffusion_scores(Z, B, inv_m, inv_u).toarray(),
            ('weighted_transition_diffusion', '', ''): _diffusion_scores(Z, W, inv_wm, inv_wu).toarray(),
        }
        usable_embedding = {}
        for (setting, seed), (E, available) in fitted.items():
            avg = S @ E
            norm = np.linalg.norm(avg, axis=1)
            nonzero = norm > 0
            avg[nonzero] /= norm[nonzero, None]
            score = avg @ E.T
            score[:, ~available] = -np.inf
            scoring[('node2vec', setting, seed)] = score
            usable_embedding[(setting, seed)] = (np.asarray((S > 0) @ available.astype(int)).ravel(), nonzero)
        for condition in CONDITIONS:
            for uid in targets:
                uid = int(uid)
                row = target_rows[uid]
                hist = histories[uid]
                seen = set(hist.movie_id) if condition == 'visible_only' else full_seen[uid]
                indices = np.flatnonzero(~np.isin(candidates, list(seen)))
                ids = candidates[indices]
                pop_ids = ids[_rank(ids, degree[indices])][:10]
                cases = {('popularity', '', ''): None, **scoring}
                for (method, setting, seed), score in cases.items():
                    reason = ''
                    embedded_seeds = ''
                    candidate_support = len(indices) if method == 'popularity' else int((degree[indices] > 0).sum())
                    if method == 'popularity':
                        recs = pop_ids
                    else:
                        values = score[row, indices]
                        if method == 'node2vec':
                            counts, nonzero = usable_embedding[(setting, seed)]
                            embedded_seeds = int(counts[row])
                            candidate_support = int(fitted[(setting, seed)][1][indices].sum())
                            if not counts[row]:
                                reason = 'no_embedded_seed'
                            elif not nonzero[row]:
                                reason = 'zero_embedding_profile'
                        elif not seed_count[row]:
                            reason = 'no_usable_seed'
                        if not reason and not np.any(values > 0):
                            reason = 'no_positive_unseen_candidate'
                        if reason:
                            recs = pop_ids
                        else:
                            # Unembedded movies never enter learned rankings.
                            finite = np.isfinite(values)
                            recs = ids[finite][_rank(ids[finite], values[finite])][:10]
                    hits = len(set(recs) & relevant[uid])
                    records.append(dict(snapshot=name, user_id=uid, method=method,
                        history_length=hname, visible_ratings=len(hist),
                        exclusion_condition=condition, embedding_setting=setting,
                        embedding_seed=seed, top_10_movie_ids=json.dumps([int(x) for x in recs]),
                        hit_count=hits, eligible_relevant_item_count=len(relevant[uid]),
                        fallback_reason=reason, usable_seed_count=int(seed_count[row]),
                        embedded_seed_count=embedded_seeds, candidate_support=candidate_support,
                        precision_at_10=hits / 10, recall_at_10=hits / len(relevant[uid])))
    return pd.DataFrame(records)


GROUP = ['snapshot', 'method', 'history_length', 'exclusion_condition', 'embedding_setting', 'embedding_seed']


def verify(results, snapshot, baseline_path=None):
    """Recompute labels, masks, metrics, cohort completeness and fallback lists."""
    catalog = set(snapshot.candidate_movies)
    relevant = snapshot.held_out_positives.groupby('user_id').movie_id.apply(set)
    seen = {('full_pre_cutoff', h): snapshot.target_history.groupby('user_id').movie_id.apply(set)
            for h in ['1', '5', '10', 'full']}
    counts = {}
    for length in HISTORY_LENGTHS:
        h = 'full' if length is None else str(length)
        visible = snapshot.visible_history(length)
        seen[('visible_only', h)] = visible.groupby('user_id').movie_id.apply(set)
        counts[h] = visible.groupby('user_id').size()
    if results.duplicated(GROUP + ['user_id']).any():
        raise ValueError('Duplicate user results')
    for _, group in results.groupby(GROUP, dropna=False):
        if set(group.user_id) != set(snapshot.target_users):
            raise ValueError('Incomplete cohort')
    pop = results.loc[results.method.eq('popularity')].set_index(['user_id','history_length','exclusion_condition'])
    allowed = {'', 'no_usable_seed', 'no_positive_unseen_candidate', 'no_embedded_seed', 'zero_embedding_profile'}
    for row in results.itertuples():
        rec = json.loads(row.top_10_movie_ids)
        hit = len(set(rec) & relevant[row.user_id])
        assert len(rec) == 10 and len(set(rec)) == 10 and set(rec) <= catalog
        assert not set(rec) & seen[(row.exclusion_condition, row.history_length)][row.user_id]
        assert row.visible_ratings == counts[row.history_length][row.user_id]
        assert row.hit_count == hit and row.eligible_relevant_item_count == len(relevant[row.user_id])
        assert np.isclose(row.precision_at_10, hit / 10)
        assert np.isclose(row.recall_at_10, hit / len(relevant[row.user_id]))
        assert row.fallback_reason in allowed
        if row.fallback_reason:
            assert row.top_10_movie_ids == pop.loc[(row.user_id,row.history_length,row.exclusion_condition),'top_10_movie_ids']
    full = results.loc[results.history_length.eq('full')]
    keys = ['user_id','method','embedding_setting','embedding_seed']
    first = full.loc[full.exclusion_condition.eq('visible_only')].set_index(keys).sort_index()
    second = full.loc[full.exclusion_condition.eq('full_pre_cutoff')].set_index(keys).sort_index()
    for col in ['top_10_movie_ids','hit_count','fallback_reason','precision_at_10','recall_at_10']:
        assert first[col].equals(second[col]), f'Full history mismatch: {col}'
    if baseline_path:
        old = pd.read_csv(baseline_path, dtype={'history_length': str}, keep_default_na=False)
        new = results.loc[results.method.isin(METHODS[:3]) & results.exclusion_condition.eq('visible_only')]
        keys = ['user_id','method','history_length']
        a, b = old.set_index(keys).sort_index(), new.set_index(keys).sort_index()
        assert a.index.equals(b.index)
        assert a.top_10_movie_ids.equals(b.top_10_movie_ids), 'Original baseline rankings changed'
    return dict(rows=len(results), users=len(snapshot.target_users), eligible_positives=len(snapshot.held_out_positives),
                checks='cohort, unique rows, catalog, masks, hits, denominators, fallback rankings, full-history equality, baseline reproduction', status='passed')


def summarize(results, snapshot, output: Path):
    """Separate seed variability from paired-user bootstrap uncertainty."""
    output.mkdir(parents=True, exist_ok=True)
    metrics = results.groupby(GROUP, dropna=False).agg(users=('user_id','size'),
        precision_at_10=('precision_at_10','mean'), recall_at_10=('recall_at_10','mean'),
        fallback_users=('fallback_reason',lambda s: s.ne('').sum()),
        mean_usable_seeds=('usable_seed_count','mean'), mean_candidate_support=('candidate_support','mean')).reset_index()
    metrics.to_csv(output / 'metrics.csv', index=False)
    results.to_csv(output / 'per_user.csv', index=False)
    fallback = results.groupby(GROUP + ['fallback_reason'],dropna=False).size().rename('users').reset_index()
    fallback.to_csv(output / 'fallback_summary.csv',index=False)
    seed_summary = metrics.loc[metrics.method.eq('node2vec')].groupby(GROUP[:-1]).agg(
        seeds=('embedding_seed','size'),precision_mean=('precision_at_10','mean'),
        precision_sd=('precision_at_10','std'),precision_min=('precision_at_10','min'),
        precision_max=('precision_at_10','max'),recall_mean=('recall_at_10','mean'),recall_sd=('recall_at_10','std')).reset_index()
    seed_summary.to_csv(output / 'embedding_seed_variation.csv',index=False)
    degree = snapshot.positive_edges.groupby('movie_id').size()
    popularity = []
    for key,g in results.groupby(GROUP,dropna=False):
        recs = [m for text in g.top_10_movie_ids for m in json.loads(text)]
        popularity.append(dict(zip(GROUP,key), recommendation_slots=len(recs),
            unique_recommended_movies=len(set(recs)), catalog_coverage=len(set(recs))/len(snapshot.candidate_movies),
            mean_positive_reference_degree=float(degree.reindex(recs,fill_value=0).mean())))
    pd.DataFrame(popularity).to_csv(output / 'recommendation_popularity.csv',index=False)
    # Average metrics within each user across predeclared seeds before resampling.
    per = results.groupby(['method','embedding_setting','history_length','exclusion_condition','user_id'])[
        ['precision_at_10','recall_at_10']].mean().reset_index()
    rng = np.random.default_rng(SPLIT_SEED)
    pairs = [('item_cosine','popularity'),('binary_diffusion','popularity'),
             ('weighted_seed_diffusion','binary_diffusion'),
             ('weighted_transition_diffusion','weighted_seed_diffusion'),('node2vec','popularity'),('node2vec','item_cosine')]
    intervals = []
    def interval(delta, info):
        boot = delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(axis=1)
        lo, hi = np.quantile(boot,[.025,.975])
        intervals.append(dict(info,users=len(delta),difference_pp=100*float(delta.mean()),
                              ci_low_pp=100*float(lo),ci_high_pp=100*float(hi)))
    for (h,c),g in per.groupby(['history_length','exclusion_condition']):
        for a,b in pairs:
            for setting in g.loc[g.method.eq(a),'embedding_setting'].unique():
                x = g.loc[g.method.eq(a)&g.embedding_setting.eq(setting)].set_index('user_id').sort_index()
                y = g.loc[g.method.eq(b)].set_index('user_id').sort_index()
                for metric in ['precision_at_10','recall_at_10']:
                    interval((x[metric]-y[metric]).to_numpy(),dict(comparison='method',history_length=h,
                        exclusion_condition=c,first=a,second=b,embedding_setting=setting,metric=metric))
    for (m,s,h),g in per.groupby(['method','embedding_setting','history_length']):
        x = g.loc[g.exclusion_condition.eq('full_pre_cutoff')].set_index('user_id').sort_index()
        y = g.loc[g.exclusion_condition.eq('visible_only')].set_index('user_id').sort_index()
        for metric in ['precision_at_10','recall_at_10']:
            interval((x[metric]-y[metric]).to_numpy(),dict(comparison='exclusion',history_length=h,
                exclusion_condition='full_pre_cutoff minus visible_only',first=m,second=m,embedding_setting=s,metric=metric))
    pd.DataFrame(intervals).to_csv(output / 'paired_differences.csv',index=False)
    return metrics
