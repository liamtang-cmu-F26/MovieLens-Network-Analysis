"""Check report figures/tables, numeric claims and final PDF structure."""
import json
import argparse
import re
from pathlib import Path
import pandas as pd
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'report'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pdf',type=Path,default=HERE/'output/team_11_final_report.pdf',help='PDF to audit; defaults to the included submission report.')
parser.add_argument('--log',type=Path,default=None,help='Optional LaTeX build log; checked for overfull boxes and undefined references when supplied.')
args=parser.parse_args()
source=(HERE/'team_11_final_report.tex').read_text()
pdf=PdfReader(args.pdf)
text='\n'.join(p.extract_text() for p in pdf.pages)
assert len(pdf.pages)<=10
assert all((float(p.mediabox.width),float(p.mediabox.height))==(612.,792.) for p in pdf.pages)
assert '??' not in text and '\ufffd' not in text
assert not re.search(r'\b(?:STUDENT ANSWER|TODO|TBD|INSERT HERE|PLACEHOLDER)\b',text,re.I)
assert len(re.findall(r'\\bibitem\{',source))>=5
assert len(re.findall(r'\\begin\{figure\*?\}',source))==5
assert len(re.findall(r'\\begin\{table\}',source))==2
for section in ['Introduction and Motivation','Previous Work and Project Context','Data and Evaluation Protocol','Network Construction and Recommendation Methods','Results and Real-World Interpretation','Conclusion','Contributions and Lessons Learned']:
    assert '\\section{'+section+'}' in source
metrics=pd.read_csv(ROOT/'outputs/milestone2/final/test/metrics.csv',dtype={'history_length':str})
values=metrics.loc[metrics.history_length.eq('full')&metrics.exclusion_condition.eq('visible_only')].groupby('method')[['precision_at_10','recall_at_10']].mean()
labels={'popularity':'Popularity','item_cosine':'Item cosine','binary_diffusion':'Binary diffusion','weighted_seed_diffusion':'Weighted seeds','weighted_transition_diffusion':'Weighted transitions','node2vec':'node2vec'}
for m,label in labels.items():
    row=f'{label} & {values.loc[m,"precision_at_10"]*100:.2f} & {values.loc[m,"recall_at_10"]*100:.2f}'
    assert row in source,row
intervals=pd.read_csv(ROOT/'outputs/milestone2/final/test/paired_differences.csv',dtype={'history_length':str})
row=intervals.loc[intervals.history_length.eq('full')&intervals.exclusion_condition.eq('visible_only')&intervals['first'].eq('node2vec')&intervals['second'].eq('item_cosine')&intervals.metric.eq('precision_at_10')].iloc[0]
for value in [row.difference_pp,row.ci_low_pp,row.ci_high_pp]: assert f'{value:.2f}' in source
pruning_dir=ROOT/'outputs/milestone2/final/pruning_ablation'
pruning=pd.read_csv(pruning_dir/'metrics.csv',dtype={'history_length':str})
graph_info=json.loads((pruning_dir/'verification.json').read_text())['graphs']
for method,label in [('full_cosine','No pruning'),('support3_only','Support $\\geq3$'),('top20_support3','Support + top-20')]:
    p=pruning.loc[pruning.method.eq(method)&pruning.history_length.eq('full')&pruning.exclusion_condition.eq('visible_only')].iloc[0]
    g=graph_info[method]
    expected=f'{label} & {g["edges"]:,} & {g["active_movies"]:,} & {p.precision_at_10*100:.2f} & {p.recall_at_10*100:.2f}'
    assert expected in source,expected
rows=pd.read_csv(pruning_dir/'per_user.csv',dtype={'history_length':str})
group=['method','history_length','exclusion_condition']
assert len(rows)==7704 and not rows.duplicated(group+['user_id']).any()
calculated=rows.groupby(group)[['precision_at_10','recall_at_10']].mean().sort_index()
exported=pruning.set_index(group)[calculated.columns].sort_index()
assert calculated.index.equals(exported.index)
assert ((calculated-exported).abs()<1e-12).all().all()
for _,group_rows in rows.groupby(group): assert len(group_rows)==321
assert 'not} a matched node2vec refit' in source
assert 'after examining the locked test' in source
if args.log is not None:
    log=args.log.read_text(errors='replace')
    assert 'Overfull' not in log
    assert not re.search(r'LaTeX Warning: (?:Citation|Reference).*undefined',log)
result=dict(pages=len(pdf.pages),letter_paper=True,abstract_words=len(re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',source,re.S)[1].split()),references=len(re.findall(r'\\bibitem\{',source)),figures=5,tables=2,metric_table_matches_csv=True,primary_interval_matches_csv=True,pruning_table_matches_csv=True,pruning_per_user_rows=7704,pruning_aggregate_recomputed=True,no_placeholders_or_unresolved_references=True,build_log_checked=args.log is not None,pruning_caveat_explicit=True)
(HERE/'.build').mkdir(exist_ok=True)
(HERE/'.build/verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
