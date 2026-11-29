# Final experiment handoff to Liam

Completed the remaining workflow in `docs/HANDOFF.md`, based on latest pulled commit `bcb3129`.

## Final test, full history, visible-only exclusion

| Method | Precision@10 | Recall@10 |
|---|---:|---:|
| Popularity | 18.19% | 5.98% |
| Item cosine | 21.18% | 6.96% |
| Binary diffusion | 20.62% | 6.97% |
| Weighted seeds | 20.62% | 7.07% |
| Weighted transitions | 20.31% | 7.09% |
| node2vec | 4.01% | 1.78% |

Node2vec is averaged over seeds 755–757; deterministic methods are not repeated as pseudo-seeds. Selected `(p,q)=(1,2)` on validation from the predeclared three-setting grid. The choice was locked before test accuracy.

## Main findings

- Item cosine has the highest full-history test Precision@10; diffusion also exceeds popularity.
- Weighted seeds change individual recommendations but have the same aggregate full-history precision as binary diffusion. The paired 95% interval is about −0.28 to +0.28 percentage points.
- Adding weighted transitions changes full-history precision by −0.31 points versus weighted seeds, with a 95% interval spanning zero (−0.81 to +0.19). This does not establish a precision improvement.
- The primary node2vec versus item-cosine precision contrast is −17.18 points; user-bootstrap 95% interval [−19.62, −14.86]. This configuration underperforms; do not characterize it as an embedding gain.
- Node2vec covers more distinct films (10.88% versus 4.94% for item cosine at full history) and recommends much less popular movies. Breadth alone does not establish relevance.
- Full pre-cutoff masking substantially changes short-history results while scores and labels stay fixed. Hidden earlier ratings supply extra seen-item information in that control; they never enter preference scoring.
- All methods/seeds have identical rankings and metrics between exclusion conditions at full history.

## Verification and exports

15,904 validation rows and 20,544 test rows passed independent checks against raw data. Original baseline rankings reproduced exactly. Checks cover cohorts, cutoffs and user separation, masks, catalog membership, hit/denominator recomputation, popularity/fallback rankings, seed availability, complete model/setting/seed combinations, resource conservation and aggregate metrics. See `outputs/milestone2/final/independent_verification.json`.

Both snapshots contain aggregate and per-user metrics, paired intervals, fallback summaries, seed-availability subgroups, seed variability and recommendation-popularity/coverage tables. Configurations include exact cutoffs, versions, hashes, seeds and model definitions. Embedding vectors are cached locally and ignored in Git; rerun commands to recreate.

## Presentation and remaining course deliverables

The final deck has nine timed main slides and five optional backups. It is saved in the connected Spaces presentation viewer and can be exported as PowerPoint. `presentation/Presenter-Notes.md` contains speaking notes and a proposed split. Sources and timing follow the earlier package and current Canvas requirements.

Team 11 presents December 2. Target 5:45; the latest announcement gives two-person teams an additional minute beyond six. The separate IEEE final report and code documentation are due December 7 at 11:59 p.m. local time. The final report has not been authored as part of this implementation/presentation task. Do not substitute the deck for that report.

No Canvas submission or email was sent. Reproduction commands: `docs/FINAL_EXPERIMENTS.md`. The code archive can be produced by `python package_final_project.py`; it omits the raw data, virtual environment, Git internals and embedding cache.
