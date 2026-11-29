# Presentation visuals

The final PowerPoint uses a cinema palette with actual MovieLens evidence.

- `cinema-hero.png`: decorative artwork made with the built-in Image Generation
  tool, used as the cover and closing background. It is not a photograph of the
  dataset or research evidence. No movie posters or copyrighted characters were
  requested. The original generated file is retained under the local Codex
  generated-images directory; this project contains the selected copy.
- `real-ratings-matrix.png`: real pre-validation-cutoff ratings, first 70
  reference-user IDs and 110 reference-catalog movie IDs. Dark cells are
  unobserved. This small excerpt does not estimate the full dataset density.
- `reference-communities.png`: a real induced reference-movie graph containing
  the 60 highest-strength movies per community, 480 movies total. Color means
  community, and a deterministic spring layout supplies positions. Full
  community sizes remain in the native bar chart.
- `diffusion-real-ratings.gif`: real 4–5-star links from a five-film reference
  excerpt. Moving resources explain seed → users → films. Normalization uses
  only the displayed excerpt; these explanatory scores are not the full-model
  recommendation scores. The seen seed is excluded from recommendation ranking.
  `diffusion_excerpt_ratings.csv` records the actual links. The animated GIF is
  embedded as GIF bytes, not replaced with a still image. Static previews may
  show only the first frame.
- `diffusion-final-frame.png`: a still of the final explanatory stage.
- `node2vec-real-walk.gif`: a second-order weighted walk using the actual
  validation reference graph, p=1, q=2, seed 755. The small displayed graph is
  an induced neighborhood excerpt; sampling probabilities use full-graph
  adjacency and cosine weights. Gold motion shows the sampled step. Colors
  show communities for display only, never as training input. The eight
  visited movie IDs/titles are recorded in `node2vec_walk.csv`. No embedding
  was refitted for this illustration.

`create_visual_assets.py` produces only presentation visuals from existing
data/graph exports. It does not fit recommenders or rerun evaluation.

## Built-in image prompt

Create a premium widescreen 16:9 editorial photographic background for a
university research presentation about movie recommendations. Sophisticated
midnight navy and warm amber cinema palette, tactile vintage 35mm film reel and
a flowing strip of film occupying the RIGHT HALF only, restrained teal
highlights resembling out-of-focus network lights, elegant dramatic projector
light and subtle fine grain. Left 55 percent must be very dark, clean negative
space to place a large white title. Photorealistic physical materials, cinematic
depth, very high-end film festival visual identity. No text, no logos, no charts,
no graphs with data, no movie posters or copyrighted characters. This is
decorative artwork, not a depiction of the MovieLens dataset.
