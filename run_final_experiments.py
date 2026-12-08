"""Run validation selection or the locked final test experiment (see --help)."""
import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')

from movielens_network.data import load_movielens
from movielens_network.milestone2_data import build_snapshot, select_target_users, VALIDATION_CUTOFF, TEST_CUTOFF
from movielens_network.milestone2_experiments import (
    GRID, SEEDS, WALK_CONFIG, METHODS, CONDITIONS, evaluate, verify, summarize, sha, write_json)

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', choices=['validation', 'test'])
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'ml-1m')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/milestone2/final')
    args = parser.parse_args()
    out = args.output_dir / args.snapshot
    out.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / 'validation_lock.json'
    if args.snapshot == 'test' and not lock_path.exists():
        parser.error('Run validation first: final test requires validation_lock.json')
    data = load_movielens(args.data_dir)
    cutoff = VALIDATION_CUTOFF if args.snapshot == 'validation' else TEST_CUTOFF
    end = TEST_CUTOFF if args.snapshot == 'validation' else None
    snapshot = build_snapshot(data.ratings, select_target_users(data.ratings), cutoff, end)
    graph_dir = ROOT / 'outputs/milestone2/communities' / args.snapshot
    if not (graph_dir / 'graph_config.json').exists():
        from movielens_network.milestone2_communities import analyze_communities
        analyze_communities(data, cutoff, args.snapshot, graph_dir)
    if args.snapshot == 'validation':
        settings = list(GRID)
    else:
        # Test settings must match the selection record created before test scoring.
        lock = json.loads(lock_path.read_text())
        assert lock['walk_config'] == WALK_CONFIG and lock['embedding_seeds'] == list(SEEDS)
        assert lock['code_sha256'] == sha(ROOT / 'movielens_network/milestone2_experiments.py'), 'Code changed since validation lock'
        assert lock['validation_per_user_sha256'] == sha(args.output_dir / 'validation/per_user.csv')
        settings = [lock['chosen_node2vec']]
    results = evaluate(snapshot,args.snapshot,graph_dir,settings,args.output_dir / 'embedding_cache' / args.snapshot)
    checks = verify(results,snapshot,ROOT / 'outputs/milestone2/validation_per_user.csv' if args.snapshot == 'validation' else None)
    metrics = summarize(results,snapshot,out)
    write_json(out / 'verification.json',checks)
    config = dict(snapshot=args.snapshot, cutoff_utc=datetime.fromtimestamp(cutoff,timezone.utc).isoformat(),
        end_utc=None if end is None else datetime.fromtimestamp(end,timezone.utc).isoformat(),
        methods=list(METHODS), conditions=list(CONDITIONS), embedding_seeds=list(SEEDS),
        settings=settings, walk_config=WALK_CONFIG, split_seed=755, reference_fraction=.7,
        histories=[1,5,10,'full'], relevance='rating >=4 in later window and common candidate catalog',
        precision_denominator=10, aggregation='macro over users; node2vec seed variation reported separately',
        fallback='positive-degree popularity, descending degree, ascending movie ID ties; condition-specific seen mask',
        graph_config=json.loads((graph_dir / 'graph_config.json').read_text()),
        graph_edges_sha256=sha(graph_dir/'movie_graph_edges.csv'), graph_nodes_sha256=sha(graph_dir/'movie_graph_nodes.csv'),
        packages={p:version(p) for p in ['numpy','scipy','pandas','networkx','gensim']},
        code_sha256=sha(ROOT/'movielens_network/milestone2_experiments.py'),
        per_user_sha256=sha(out/'per_user.csv'))
    write_json(out/'experiment_config.json',config)
    if args.snapshot == 'validation':
        eligible = metrics.loc[metrics.method.eq('node2vec') & metrics.exclusion_condition.eq('visible_only')]
        # Equal-size user cohorts make this an equal average over histories and seeds.
        scores = eligible.groupby('embedding_setting').precision_at_10.mean()
        chosen = sorted(settings,key=lambda s:(-scores[s['name']],s['name']))[0]
        lock = dict(created_utc=datetime.now(timezone.utc).isoformat(),
            primary_metric='macro Precision@10, equal average of four histories and three seeds, visible_only validation',
            primary_test_comparison='node2vec versus item_cosine at full history, visible_only; paired users, seed-averaged node2vec',
            secondary_comparisons='other histories, weighted variants and exclusion conditions are exploratory; no multiplicity correction',
            validation_setting_scores=scores.to_dict(),chosen_node2vec=chosen,
            embedding_seeds=list(SEEDS),walk_config=WALK_CONFIG,
            code_sha256=config['code_sha256'],validation_per_user_sha256=config['per_user_sha256'],
            methods=list(METHODS),conditions=list(CONDITIONS),graph_neighbors=20,min_shared_users=3)
        write_json(lock_path,lock)
        print('Validation settings locked:', chosen,flush=True)
    print(checks,flush=True)
    print(metrics.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
