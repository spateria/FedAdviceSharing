# Build the technical report PDF: FAWM_technical_report.md + gen/report_data.md -> build/fawm_technical_report.html -> PDF via headless Chrome.
# Minimal Markdown renderer (headings, paragraphs, pipe tables, bullet lists, fenced code, bold, italics, inline code, horizontal rules).
import os, re, os, html, subprocess
H = os.path.dirname(os.path.abspath(__file__)); B = f'{H}/build'; os.makedirs(B, exist_ok=True)
md = open(f'{H}/FAWM_technical_report.md').read()
md = re.sub(r'<!-- VERIFICATION APPENDIX.*?-->', '', md)
# per-seed table from the generated LaTeX (final protocol)
ps = open(f'{H}/gen/table_perseed.tex').read().strip().splitlines()
rows = ['| Setting | Arm | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | mean ± sd | worst | Wilcoxon p vs merged |', '|' + '---|' * 13]
for r in ps:
    cells = [c.strip() for c in r.replace('\\\\', '').split('&')]; cells = [c.replace('$\\pm$', '±') for c in cells]
    n_seed = len(cells) - 5; cells = cells[:2] + cells[2:2 + n_seed] + [''] * (8 - n_seed) + cells[2 + n_seed:]
    rows.append('| ' + ' | '.join(cells) + ' |')
md = md.replace("Per-seed values, standard deviations and Wilcoxon p-values: `docs/paper/gen/table_perseed.tex`.", "Per-seed values, standard deviations and Wilcoxon p-values (fleet means per seed; blank = seed not yet evaluated):\n\n" + '\n'.join(rows) + '\n')
def tex_rows_to_md(path, header):
    rows = [l.strip() for l in open(path).read().strip().splitlines() if l.strip() and not l.strip().startswith('\\midrule')]
    out = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join('---' for _ in header) + ' |']
    for l in rows:
        cells = [c.strip().replace('\\%', '%').replace('\\quad', '').replace('$\\sigma = ', 'sigma = ').replace('$', '').replace('\\\\', '') for c in l.rstrip('\\').split('&')]
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)
def numtex(name):
    m = _re.search(r'\\newcommand\{\\' + name + r'\}\{(.*?)\}', open(f'{H}/gen/numbers.tex').read()); return m.group(1) if m else '?'
import re as _re
md = md.replace('{{TABLE_MAIN}}', tex_rows_to_md(f'{H}/gen/table1.tex', ['Setting', 'Centralised own', 'Centralised + planner', 'Alone', 'Direct', 'Own map', 'Single map', 'TTGS own', '**Merged map** (large: / with bridge)']).replace('\\textbf{', '**').replace('}', '**'))
md = md.replace('{{TABLE_FLEET}}', tex_rows_to_md(f'{H}/gen/table_fleetsize.tex', ['Agents', 'Alone', 'Direct', 'Own map', 'Single map', '**Merged map**', 'Seeds']).replace('\\textbf{', '**').replace('}', '**'))
md = md.replace('{{SEEDS_NOTE}}', f"Seeds evaluated in this build: point {numtex('PointSeeds')}, ant {numtex('AntSeeds')}, large ant {numtex('LargeSeeds')}, puzzle {numtex('PuzzleSeeds')} of 8; the table is regenerated from the JSON files by `make_tables.py` at every build.")
md = md.replace('{{TABLE_REV}}', tex_rows_to_md(f'{H}/gen/table_rev.tex', ['Condition', 'Point', 'Ant']) if os.path.exists(f'{H}/gen/table_rev.tex') else '(pending)')
md = md.replace('{{REV_FLAGS}}', ('\n\n```\n' + open(f'{H}/gen/rev_flags.txt').read().strip() + '\n```\n') if os.path.exists(f'{H}/gen/rev_flags.txt') else '(pending)')
import re as _re
m = _re.search(r'\\newcommand\{\\PuzzleStockBand\}\{(.*)\}', open(f'{H}/gen/numbers.tex').read())
md = md.replace('{{PUZZLE_STOCK_BAND}}', m.group(1) if m else '(pending)')
md += '\n\n' + open(f'{H}/gen/report_data.md').read()
def inline(t):
    t = html.escape(t, quote=False); t = re.sub(r'`([^`]+)`', r'<code>\1</code>', t); t = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', t); t = re.sub(r'(?<![\w*])\*([^*\n]+)\*(?!\w)', r'<i>\1</i>', t); return t
out = []; lines = md.splitlines(); i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith('```'):
        j = i + 1
        while j < len(lines) and not lines[j].startswith('```'): j += 1
        out.append('<pre>' + html.escape('\n'.join(lines[i + 1:j])) + '</pre>'); i = j + 1; continue
    if l.startswith('|'):
        j = i
        while j < len(lines) and lines[j].startswith('|'): j += 1
        tb = [r.strip().strip('|').split('|') for r in lines[i:j] if not re.match(r'^\|\s*-{3,}', r)]
        out.append('<table>' + ''.join('<tr>' + ''.join(('<th>' if k == 0 else '<td>') + inline(c.strip()) + ('</th>' if k == 0 else '</td>') for c in row) + '</tr>' for k, row in enumerate(tb)) + '</table>'); i = j; continue
    m = re.match(r'^(#{1,4}) (.*)', l)
    if m: n = len(m.group(1)); out.append(f'<h{n}>{inline(m.group(2))}</h{n}>'); i += 1; continue
    if l.startswith('- ') or re.match(r'^\d+\. ', l):
        j = i; items = []
        while j < len(lines) and (lines[j].startswith('- ') or re.match(r'^\d+\. ', lines[j])): items.append(re.sub(r'^(- |\d+\. )', '', lines[j])); j += 1
        tag = 'ol' if re.match(r'^\d+\. ', l) else 'ul'; out.append(f'<{tag}>' + ''.join(f'<li>{inline(x)}</li>' for x in items) + f'</{tag}>'); i = j; continue
    if l.strip() == '---': out.append('<hr>'); i += 1; continue
    if not l.strip(): i += 1; continue
    j = i; para = []
    while j < len(lines) and lines[j].strip() and not lines[j].startswith(('#', '|', '- ', '```', '---')) and not re.match(r'^\d+\. ', lines[j]): para.append(lines[j]); j += 1
    out.append('<p>' + inline(' '.join(para)) + '</p>'); i = j
css = """@page{size:A4;margin:20mm 18mm 22mm 18mm} body{font-family:Georgia,'Times New Roman',serif;font-size:10pt;line-height:1.35;max-width:none;margin:0} h1{font-size:18pt;margin:0 0 6pt} h2{font-size:13.5pt;margin:16pt 0 6pt;break-after:avoid;border-bottom:1px solid #999;padding-bottom:2pt} h3{font-size:11pt;margin:12pt 0 4pt;break-after:avoid} h4{font-size:10pt;margin:8pt 0 2pt}
p{margin:0 0 6pt;text-align:justify} table{border-collapse:collapse;font-size:8.3pt;margin:6pt 0;break-inside:auto} th,td{border:0.5px solid #999;padding:2pt 4pt;text-align:left;vertical-align:top} th{background:#eee} pre{font-family:Menlo,Consolas,monospace;font-size:8pt;background:#f4f4f4;padding:6pt;white-space:pre-wrap;border:0.5px solid #ccc} code{font-family:Menlo,Consolas,monospace;font-size:8.6pt} ul,ol{margin:0 0 6pt 0;padding-left:18pt} li{margin-bottom:2pt;text-align:justify} hr{border:0;border-top:1px solid #999;margin:14pt 0}"""
doc = f'<!doctype html><html><head><meta charset="utf-8"><title>FAWM technical report</title><style>{css}</style></head><body>{"".join(out)}</body></html>'
open(f'{B}/fawm_technical_report.html', 'w').write(doc)
r = subprocess.run(['google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox', f'--print-to-pdf={B}/fawm_technical_report.pdf', '--no-pdf-header-footer', f'file://{B}/fawm_technical_report.html'], capture_output=True, text=True, timeout=600)
print('pdf bytes', os.path.getsize(f'{B}/fawm_technical_report.pdf') if os.path.exists(f'{B}/fawm_technical_report.pdf') else r.stderr[-400:])
