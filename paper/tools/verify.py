"""Validate the manuscript evidence and self-contained LaTeX inputs."""
from pathlib import Path
import csv, json, re, statistics, subprocess, sys
root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, str(root/'tools/summarize.py')], check=True)
rows = list(csv.DictReader((root/'evidence/final-requests.csv').open()))
assert len(rows) == 10000
for i, row in enumerate(rows,1):
    assert int(row['request']) == i
    assert int(row['elapsed_ns']) > 0
    assert int(row['pixel_bytes']) == 7840000
    assert int(row['compute_read_bytes']) + int(row['reader_read_bytes']) == 7840000
    assert int(row['matching_classes']) == 10000
    assert int(row['matching_logits']) == 100000
ns = sorted(int(row['elapsed_ns']) for row in rows)
a = json.loads((root/'evidence/final-result.json').read_text())
assert abs(statistics.mean(ns[:1000])/1e6 - a['fastest_decile_mean_ms']) < 1e-12
assert statistics.median(ns)/1e6 == a['median_ms']
assert ns[9499]/1e6 == a['p95_ms']
assert ns[9899]/1e6 == a['p99_ms']
assert ns[0]/1e6 == a['min_ms'] and ns[-1]/1e6 == a['max_ms']
assert a['correct_images']/100 == a['accuracy_percent'] == 96.52
sources = [root/'main.tex', root/'hardware-appendix.tex', *sorted((root/'tables').glob('*.tex'))]
text = '\n'.join(p.read_text() for p in sources)
assert not re.search(r'\b[0-9a-fA-F]{32,64}\b', text)
assert not re.search(r'pending|TODO|TBD|19\.27|19\.83|0\.54\b', text)
assert '0.491' not in text and '0.490955' not in text
assert text.count('0.462971037') >= 3
assert text.count('\\includegraphics') == 5
for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text):
    assert (root/name).is_file(), name
for name in re.findall(r'\\input\{([^}]+)\}',text):
    assert (root/(name+'.tex')).is_file(), name
for key in re.findall(r'\\cite\{([^}]+)\}',text):
    for k in key.split(','):
        assert re.search(r'@\w+\{'+re.escape(k)+',',(root/'references.bib').read_text()),k
assert '\\printFrontAbstract' in (root/'main.tex').read_text()
print('PASS: 10,000 final requests; final statistics, 5 figures, LaTeX inputs and references.')

figures = json.loads((root/'evidence/analysis-figures.json').read_text())
ablation = json.loads((root/'evidence/ablation-summary.json').read_text())
assert figures['requests'] == len(rows)
assert figures['histogram_overflow_count'] == sum(int(row['elapsed_ns'])/1e6 > figures['histogram_max_ms'] for row in rows)
assert abs(figures['formal_score_ms'] - a['fastest_decile_mean_ms']) < 1e-12
for x,y in zip(figures['speedup_vs_teacher'],ablation):
    assert abs(x-y['speedup_vs_teacher']) < 1e-9
assert 'Relative time' not in (root/'tables/ablation.tex').read_text()
print('PASS: figure summaries agree with raw records; histogram overflow retained; speedup unit explicit.')
