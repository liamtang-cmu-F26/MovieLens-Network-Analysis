# Final report

`team_11_final_report.tex` is the editable report source. It uses the standard
`IEEEtran` conference class on US Letter paper with numbered IEEE references.
The submission PDF is `output/team_11_final_report.pdf`.

From the repository root:

```powershell
python run_pruning_ablation.py
python report/build_figures.py
cd report
tectonic --outdir output team_11_final_report.tex
```

Use a local TeX installation with IEEEtran instead of Tectonic if preferred.
`pdflatex team_11_final_report.tex` (twice) resolves the internal references.
Python figures require the project dependencies. Figure PDFs are included, so
compiling the saved report does not require refitting models or regenerating data.

The original locked experiments remain unchanged. The pruning control was
performed after presentation feedback and is explicitly exploratory. It changes
the graph under an unchanged cosine scorer; it does not refit unpruned node2vec.
Its full cosine rankings exactly reproduce the original test baseline across
all four histories and both masks. Results, paired intervals, and verification
are in `outputs/milestone2/final/pruning_ablation/`.

`build_figures.py` uses only saved CSVs. It emits five PDF/PNG figures and numeric
table row files. The generated rows are included inline in the current report
to avoid an input-file alignment issue in XeTeX; when rebuilding, the script
updates those marked source sections from the CSVs as well.

The course requires separate Gradescope submissions for the final report PDF
and `team_11_project_code.zip`. The deadline shown in Gradescope is December 8,
2026 at 2:59 a.m. Eastern, equivalent to December 7 at 11:59 p.m. Pacific.
No submission is performed by the report builder.

To audit the included PDF from a fresh checkout, install the optional PDF
dependency and run:

```powershell
python -m pip install -r report/requirements-report.txt
python report/verify_report.py
```

`--pdf PATH` audits an alternate PDF. `--log PATH` optionally checks a LaTeX
build log for overfull boxes and unresolved references. Neither option needs
the author's private build directory.
