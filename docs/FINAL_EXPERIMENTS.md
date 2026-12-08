# Final experiment reproduction

Run commands from the repository root, using Python 3.10 or later. On Windows,
replace `python` with `.\.venv\Scripts\python.exe` if the environment is inactive.
Install `python -m pip install -r requirements.txt` first. MovieLens data stays
local in `ml-1m` and is not redistributed with the source code.

```powershell
python run_milestone2.py audit
python run_milestone2.py evaluate
python run_milestone2.py report
python run_final_experiments.py validation
python run_final_experiments.py test
python report_final_experiments.py
python verify_final_results.py
```

The original `evaluate`/`report` commands retain their three-method validation
interface. Expanded results are separate under `outputs/milestone2/final/`.
`validation_lock.json` is written after validation and before any final test
accuracy is computed. Test refuses missing locks, changed experiment code,
changed validation results, or changed walk settings. Do not retune on test.
Rerunning validation intentionally creates a new selection and lock; preserve
the original exports if carrying out a new study after seeing test results.

## Commands and parameters

`run_final_experiments.py` requires `validation` or `test`. `--data-dir PATH`
defaults to `ml-1m`; it must contain the official `ratings.dat`, `movies.dat`
and `users.dat`. `--output-dir PATH` changes the experiment destination and
must be the same for validation and test so the lock can be found. Graph exports
come from `outputs/milestone2/communities/{snapshot}`; missing exports are built
using the existing `communities` code. `report_final_experiments.py` reads the
default output directory, validates no models and refits nothing.

Fixed settings in `milestone2_experiments.py` are part of this experiment,
not a post-test tuning interface. Grid: `(p,q)=(1,1),(1,0.5),(1,2)`; seeds
755, 756, 757; dimensions 32; ten walks per active movie, length 40; context
window five; five skip-gram epochs; five negative samples; one worker. All
positive graph weights enter transition probabilities. The return bias is
1/p, adjacent-to-previous bias 1, and otherwise 1/q. Gensim 4.4+ fits
skip-gram; this repository implements the second-order walks directly.
Embeddings are unit normalized, and liked-film vectors are averaged and
renormalized. Isolates receive no embedding. Embeddings and full configuration
hashes are cached locally and ignored by Git; they can be recreated.

## Protocol and scoring

See `HANDOFF.md` for the original experiment definition. The fixed 70/30 user
assignment uses seed 755. Only reference users before each cutoff train models;
target users supply scoring history only. Validation covers December 2 through
December 29, 2000; test covers the later window. Exact UTC boundaries are in
`experiment_config.json`. Targets need at least ten pre-cutoff ratings and a
later eligible like. Therefore first-1/5/10 are simulated limited-history
conditions among established users, not genuine new-user cold start.

Six methods are popularity, item cosine, binary diffusion, weighted-seed
diffusion and weighted-transition diffusion, plus node2vec. Four stars have
weight one; five stars weight two. The first weighted method changes only the
seed; the second also weights and strength-normalizes reference transitions.
Weights below four are zero. Inverse zero degrees/strengths are zero.

All six rank the same reference-rated catalog. At 1, 5, 10 and full history,
`visible_only` masks every visible rating including dislikes.
`full_pre_cutoff` uses the identical scores but masks all pre-cutoff ratings,
including the hidden ones. This control supplies extra seen-item information,
and is not a deployable assumption if that information is unavailable. Later
positive labels and relevant counts are identical between controls. At full
history both controls must yield identical rankings and metrics.

Node2vec uses the pruned cosine projection (top-20 neighbour union, at least
three shared positive reference users), while item cosine uses the full
projection and diffusion uses the original bipartite incidence. This difference
in model support is part of the comparison, not an isolated test of embedding
quality. Unembedded movies have negative-infinite learned scores. All methods
use the same condition-specific popularity fallback if there is no usable
seed/profile or no positively scored unseen candidate. Ties use movie ID.

Precision@10 divides hits by ten; Recall@10 divides hits by that user's later
eligible likes. Both are macro averages. The validation selection objective is
the equal mean Precision@10 over four histories and three embedding seeds in
the `visible_only` condition. Ties use setting name. The predeclared primary
test contrast is full-history node2vec minus item cosine under `visible_only`.
Other comparisons are exploratory, without multiple-comparison correction.

## Exports and interpretation

Each snapshot contains `metrics.csv`, `per_user.csv`, `paired_differences.csv`,
`fallback_summary.csv`, `embedding_seed_variation.csv`,
`recommendation_popularity.csv`, `verification.json`, and `experiment_config.json`.
Method IDs map to descriptive labels in `report_final_experiments.py`.
Blank embedding seed/setting means a deterministic method. Per-user records
contain top ten original MovieLens IDs, hit and relevant counts, masks,
visible-rating count, usable/embedded seed counts, candidate support,
fallback reason and both metrics. `candidate_support` is the number of unseen
positive-degree movies for incidence methods, unseen embedded movies for
node2vec, and unseen catalog movies for popularity; it does not imply a
positive score for every such movie. Popularity coverage is unique recommended
films divided by the full candidate catalog, per seed. Degree measures are
counts of positive reference users, not global ratings or viewership.

Paired intervals are percentile bootstraps of 10,000 user resamples (seed 755).
For node2vec, average each user's metric over three embedding seeds before
resampling; seeds are not additional independent users. The seed-variation
table separately gives the sample SD and range of aggregate precision and
the SD of recall across those three fits. Intervals are conditional on one
snapshot, not uncertainty across datasets or periods.

Verification checks original baseline ranking reproduction, complete cohorts,
catalog and exclusion compliance, unique top tens, recomputed hits and
denominators, shared fallback rankings and full-history equality. All checks
use real experiment records. The saved configuration records graph hashes,
library versions and exact cutoffs. Scientific figures and presentation data
are generated from the saved exports, without manual metric transcription.

Experiment and cache text hashes normalize CRLF to LF so the saved lock works
after cloning on Windows or Linux. The lock records a post-evaluation hash
portability patch. It changed no scores, validation selection, seeds or primary
comparison, and retained the original lock time. Nested original community
metadata preserves the graph exporter's source-byte hashes as provenance.

## Limitations

Offline positive ratings do not identify relevance for unrated films. The
MovieLens 1M sample is historical and selective. Graph pruning limits node2vec
coverage. Only a small embedding grid is explored, and neither degree-preserving
null tests nor graph-threshold sensitivity were performed in the original locked study. Genre communities
are descriptive, multi-label and partly seed-dependent; they do not prove
causal preferences. These limits should remain in the presentation/report.

## Post-presentation pruning control (December 7)

`python run_pruning_ablation.py` performs a separate exploratory test prompted by
presentation feedback. It holds cosine scoring, seed construction, users,
catalog, labels, ties, masks and fallback fixed while comparing full positive
cosine edges, shared-user support at least three, and support plus the top-20
neighbor union. It evaluates all four histories and both masks. Full cosine
exactly reproduces every saved original item-cosine ranking. The primary lock
and original results are untouched. This is not an unpruned node2vec refit.

Outputs are under `final/pruning_ablation/`: metrics, per-user top tens,
10,000-resample paired-user intervals, and verification/configuration.
Full-history visible-only precision is 21.18%, 21.18%, and 21.43%; pruned-minus-full
precision is +0.25 pp with interval [-0.75, 1.28]. This does not establish an
improvement. Active movie counts are 3,450, 3,115, and 3,115 respectively.
The report is a separate deliverable; its documents and build assets are not
versioned with the code. The saved pruning metrics supply Table II and Figure 5.
