# Final project presentation

The current visual edition is
**`output/Team11_Final_Presentation_Cinema.pptx`**. Use this PowerPoint file for
the cinema theme, real-data images and embedded diffusion GIF. The earlier
Spaces deck remains the text-focused version; image saving failed there, so
the redesigned PowerPoint was produced with Artifact Tool locally. It contains
**nine main slides** plus **five optional backup slides**. The main talk targets
5:45, with a proposed speaking split in the notes. Team 11 presents December 2.

All 14 slides use a consistent dark navy theme, including chart backgrounds,
axes, legends, tables and backup slides. The theme update preserves every
charted value and the embedded animation.

The latest local copy is `Team11_Final_Presentation_Dark_Animated.pptx` in
`Final Project Deliverables`. Its blue-and-white styling is preserved. It has
two embedded GIF explanations: movie–user–movie diffusion on slide 4 and a
weighted node2vec walk on slide 12. All 14 slides have native, click-controlled
Fade transitions; slides do not advance automatically. Use PowerPoint Slide
Show for motion, since static previews show only individual GIF frames.

The same PowerPoint is copied to the workspace's `Final Project Deliverables`
folder. Slide 4 contains the actual animated GIF; slide previews may show one
frame. `assets/README.md` describes data provenance and the cinema artwork
prompt. No recommendation fitting or test evaluation was rerun for the redesign.

`Presenter-Notes.md` contains the same speaking notes, timing and source links.
`final_deck.mjs` contains the result/backup authoring callbacks for Artifact
Session; they use `outputs/milestone2/final/presentation_data.json`, generated
from the actual saved metrics. Do not run those callbacks twice on an existing
deck without first removing the slides they add. They append slides and are
not a standalone PowerPoint generator. Main charts and the metric table are
editable native presentation objects.

Data plots for reuse are under `outputs/milestone2/final/figures/`. They cover
validation/test accuracy, paired intervals, exclusion controls, fallback use,
catalog coverage and reference popularity. Existing community plots remain
under `outputs/milestone2/communities/`.

The final report is a separate IEEE-format deliverable. This deck and code
archive do not replace it. Requirements and deadlines are recorded in
`docs/FINAL_PRESENTATION_REQUIREMENTS.md`.
