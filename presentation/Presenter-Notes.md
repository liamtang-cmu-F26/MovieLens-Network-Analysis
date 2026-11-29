# Final presentation speaking notes

Main talk: slides 1–9, 5 minutes 45 seconds. Slides 10–14 are optional backup.

## Slide 1

Karthik · 15 seconds. We ask whether movie-network structure improves top-ten recommendations, particularly when the observed rating history is small. We now compare interpretable communities, diffusion and graph embeddings under a global-time evaluation.

## Slide 2

Karthik · 35 seconds. Popularity recommends broadly successful films. Item filtering personalizes from shared rating patterns; resource diffusion and node2vec use different network representations. Our contribution is a controlled comparison of these choices at first 1, 5, 10 and all earlier ratings, together with descriptive movie communities. Item cosine is also a network projection; this is a comparison of scoring rules rather than network versus non-network. Sources: Sarwar et al. (2001), https://doi.org/10.1145/371920.372071 ; Zhou et al. (2007), Physical Review E 76 046115, https://arxiv.org/abs/0707.0540 ; Grover and Leskovec (2016), https://snap.stanford.edu/node2vec/ .

## Slide 3

Liam · 50 seconds. We moved beyond the M1 per-user 80/20 pilot to a globally time-consistent protocol. Split users once with seed 755. Train from reference users strictly before the cutoff, never from target histories. Validation uses the December 2 cutoff until December 29; final test starts at December 29 23:43:34 UTC. Targets need at least ten earlier ratings and at least one later positive in the reference-rated catalog. Four histories use the same target cohort and fixed later labels within a snapshot. Precision is hits divided by ten; recall is hits divided by the number of later eligible likes, averaged per user. These are historical offline results and simulated history restriction, not genuine new-user cold start. Sources: repository milestone2_data.py and cohort_audit.csv; https://grouplens.org/datasets/movielens/1m/ . M1 metrics are not directly comparable because its split and users differed.

## Slide 4

Karthik · 45 seconds. Binary diffusion conserves resource by dividing first by movie degree and then by reference-user degree. Weighted seeds give a four-star like weight one and five-star like weight two, changing only target input. Weighted transitions also replace the reference incidence with weights one and two and normalize by strengths, separating the two effects. Node2vec uses a pruned weighted cosine graph; we normalize movie vectors, average visible liked-film vectors and normalize that profile before cosine scoring. Isolates have no learned vector. Popularity and cosine baselines remain fixed. Ties use ascending movie ID; every fallback applies the same seen mask. Source: docs/HANDOFF.md; milestone2_experiments.py. The embedding graph uses the union of each film’s top twenty supported neighbours, with at least three common reference users, unlike the full cosine graph.

## Slide 5

Liam · 35 seconds. Community detection uses only earlier reference-user likes. Movies are linked by positive-rating cosine, retaining the union of each movie’s twenty strongest neighbours supported by at least three users. Weighted Louvain finds eight communities at the fixed seed. Horror and children’s films have recognizable concentrations, while broad drama spans groups. Multi-label genre percentages can sum above one hundred. Modularity is descriptive, not a null-model significance test. Across three optimization seeds the count stays eight, but ARI around point five six to point six four shows meaningful boundary variation. These groups support interpretation of audiences; they do not establish that embeddings will improve recommendations. Sources: outputs/milestone2/communities/validation/community_summary.csv, community_genres.csv, community_stability.csv and graph_config.json. These are validation communities; test labels have no automatic correspondence.

## Slide 6

Karthik · 55 seconds. The final test has 321 users and fixed later likes. Each curve changes the scoring history, not the users or labels. At full history Item cosine achieves 21.18% precision versus 18.19% for popularity. Binary diffusion is 20.62%, weighted seeds 20.62%, and weighted transitions 20.31%. The selected node2vec setting reaches 4.01% averaged across three seeds. Thus recognizable communities do not automatically translate into better recommendations. Short-history results mix users with useful seeds and shared popularity fallbacks; we must not interpret them as a pure personalization effect. Sources: outputs/milestone2/final/test/metrics.csv and embedding_seed_variation.csv. These are final test measurements, distinct from M1’s per-user split.

## Slide 7

Liam · 45 seconds. The visible-only rule may recommend a film that the target rated earlier but whose rating we hid. We therefore hold scores and labels fixed and mask all earlier films in a control. With one rating visible, the item-cosine precision change is 7.69 percentage points. This is an evaluator-information effect, not better preference learning. At full history the conditions match exactly for every method and seed, as required. Weighting also has separable effects: the full-history weighted-seed minus binary contrast is 0.00 points; adding weighted reference transitions changes it by -0.31 points. These exploratory differences should be read with the paired intervals in the backup and exported tables. Sources: test metrics.csv, paired_differences.csv and independent_verification.json.

## Slide 8

Liam · 35 seconds. Our practical finding is to keep a strong inexpensive similarity baseline rather than assume embeddings improve ranking. Communities remain useful for describing shared audience structure. The predeclared primary contrast is full-history node2vec minus item cosine: -17.18 percentage points, with a 95 percent paired-user bootstrap interval from -19.62 to -14.86. We average each user over the three embedding seeds before resampling users; we do not treat seeds as extra users. These intervals are conditional on this snapshot. Unrated items have unknown relevance; the historical sample and pruned graph constrain generalization. Recency-aware histories and content support for isolates are reasonable next experiments, not demonstrated improvements. Sources: final/test/paired_differences.csv; experiment_config.json; docs/FINAL_EXPERIMENTS.md.

## Slide 9

Karthik · 30 seconds. Liam led data preparation and the globally timed cohorts, reference graph and community interpretation, as documented in the repository handoff. I led the recommendation methods, weighted variants, graph embeddings and expanded evaluation. This final deck brings those strands together. Our main lessons are to lock choices before test scoring, preserve a common catalog and fallback rule, distinguish hidden-history exclusions from preference evidence, and report negative findings. These choices make the results easier to explain and reproduce. Thank you. Sources: Liam’s Nov 24 email, docs/HANDOFF.md, repository commit history and M1 division of work. Proposed speaking split: Karthik slides 1,2,4,6,9; Liam slides 3,5,7,8. Main talk totals 345 seconds.

## Slide 10

Optional backup, outside the timed main talk. Recall@10 is hits divided by each user’s eligible later positive-film count, then averaged across the same 321 users. It is not precision rescaled by one global denominator. Source: outputs/milestone2/final/test/metrics.csv.

## Slide 11

Optional backup. Coverage is the number of unique films recommended divided by the 3,606-film test catalog, computed separately per embedding seed and then averaged. Popularity is the mean number of positive reference-user ratings attached to recommended films. No claim of recommendation fairness or user satisfaction follows from these two descriptive measures. Source: final/test/recommendation_popularity.csv.

## Slide 12

Optional backup. All graph weights enter second-order walk probabilities. Weighted node2vec uses factor 1/p for return, one for a neighbour of the previous node and 1/q otherwise. Model fitting omits isolates and uses no genres, community labels, target histories or evaluation labels. The selection objective equally weights all four histories and three seeds in visible_only validation. Choice was recorded before test accuracy. Primary test comparison was full-history node2vec versus item cosine. Other contrasts are exploratory with no multiplicity correction. Source: final/validation_lock.json and final/test/experiment_config.json. Test reference cutoff: December 29, 2000 23:43:34 UTC.

Animation cue for slide 12: the gold marker follows one actual weighted node2vec walk (p=1, q=2) through the validation reference movie graph. The displayed neighborhood is an excerpt; sampling uses the full graph. Community colors aid interpretation and never enter model training. No embedding or recommendation evaluation was rerun for this animation. Source: presentation/assets/node2vec_walk.csv.

## Slide 13

Optional backup. Source: outputs/milestone2/final/test/metrics.csv. Each metric is a macro average across users. Node2vec seed means are averaged equally. See embedding_seed_variation.csv for across-training-seed SD and range. Paired user-bootstrap confidence intervals are in paired_differences.csv; no seed run is treated as another independent user.

## Slide 14

Sources: [1] https://files.grouplens.org/datasets/movielens/ml-1m-README.txt and https://doi.org/10.1145/2827872 ; [2] https://doi.org/10.1145/371920.372071 ; [3] https://arxiv.org/abs/0707.0540 and https://doi.org/10.1103/PhysRevE.76.046115 ; [4] https://snap.stanford.edu/node2vec/ and https://doi.org/10.1145/2939672.2939754 ; [5] https://arxiv.org/abs/0803.0476 . All experimental metrics are this project’s computations, not figures reported in those sources. Course requirements: https://canvas.cmu.edu/courses/55506/files/15241117 ; schedule https://canvas.cmu.edu/courses/55506/files/15238920 ; logistics https://canvas.cmu.edu/courses/55506/discussion_topics/877789 .