# Render main.tex (the subset of LaTeX this paper uses) to HTML, then to PDF with headless Chrome. No TeX on this machine.
# Usage: python3 -I tex2html.py  -> build/fawm_paper.html, build/fawm_paper.pdf. Equations are rendered as plain text with Unicode symbols.
import re, os, subprocess, html
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(H, 'build'); os.makedirs(B, exist_ok=True)
src = open(f'{H}/main.tex').read(); src = src.replace('\\input{appendix}', open(f'{H}/appendix.tex').read())
src = re.sub(r'\\input\{gen/numbers(_stitch)?\}', '', src)
src = re.sub(r'\\input\{(gen/[^}]+)\}', lambda m: open(f'{H}/{m.group(1)}.tex').read(), src)
src = re.sub(r'(?<!\\)%.*', '', src)
src = src.replace('\\begin{remark}', '\\begin{proposition}').replace('\\end{remark}', '\\end{proposition}')
# macros
macros = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}', open(f'{H}/gen/numbers.tex').read() + open(f'{H}/gen/numbers_stitch.tex').read()))
macros.update({'fawm': 'FAWM', 'tauthr': 'τ'})
for k in sorted(macros, key=len, reverse=True): src = re.sub(r'\\' + k + r'(?![A-Za-z])', macros[k], src)
src = src.replace('\\ ', ' ')
# bib
bib = {}
for m in re.finditer(r'@\w+\{(\w+),\s*title=\{(.*?)\},\s*author=\{(.*?)\},\s*booktitle=\{(.*?)\},\s*year=\{(\d+)\}(?:,\s*note=\{(.*?)\})?', open(f'{H}/refs.bib').read()):
    key, title, authors, venue, year, note = m.groups(); al = [a.strip() for a in authors.split(' and ')]
    last = [a.split(',')[0].strip() if ',' in a else a.split()[-1] for a in al if a != 'others']
    short = last[0] + (' et al.' if len(al) > 2 or 'others' in al else (' and ' + last[1] if len(last) == 2 else ''))
    bib[key] = dict(title=title, authors=authors.replace(' and others', ' et al.').replace(' and ', ', '), venue=venue, year=year, short=short, note=note or '')
body = src[src.index('\\begin{document}') + len('\\begin{document}'):src.index('\\end{document}')]
title = re.search(r'\\icmltitle\{(.*?)\}\n', body, re.S).group(1).replace('\\\\', ' ')
body = body[body.index('\\printAffiliationsAndNotice{}') + len('\\printAffiliationsAndNotice{}'):]
# numbering pass
labels = {}; counters = dict(sec=0, sub=0, fig=0, tab=0, prop=0, eq=0); appendix = False
def sec_num(): return (chr(64 + counters['sec']) if appendix else str(counters['sec']))
out = []; pos = 0
tokens = re.finditer(r'\\appendix|\\section\{(.*?)\}\n\\label\{(.*?)\}|\\section\{(.*?)\}|\\subsection\{(.*?)\}|\\begin\{(figure\*?|table\*?)\}|\\begin\{(?:proposition|remark)\}(\[(.*?)\])?|\\label\{(.*?)\}', body)
parts = []  # rebuild body with numbering markers
for t in tokens:
    parts.append(body[pos:t.start()]); pos = t.end(); s = t.group(0)
    if s == '\\appendix': appendix = True; counters['sec'] = 0; parts.append(''); continue
    if t.group(1) is not None or t.group(3) is not None:
        counters['sec'] += 1; counters['sub'] = 0; name = t.group(1) or t.group(3); n = sec_num()
        if t.group(2): labels[t.group(2)] = ('Appendix' if appendix else 'Section', n)
        parts.append(f'\n<h2 id="{t.group(2) or ""}">{n}. {name}</h2>\n' if not appendix else f'\n<h2 id="{t.group(2) or ""}">Appendix {n}. {name}</h2>\n'); continue
    if t.group(4) is not None: counters['sub'] += 1; parts.append(f'\n<h3>{sec_num()}.{counters["sub"]} {t.group(4)}</h3>\n'); continue
    if t.group(5) is not None:
        env = t.group(5); kind = 'fig' if env.startswith('figure') else 'tab'; counters[kind] += 1; parts.append(f'\\begin{{{env}}}[[{counters[kind]}]]'); continue
    if t.group(6) is not None or s.startswith(("\\begin{proposition}","\\begin{remark}")):
        counters['prop'] += 1; parts.append(f'\\begin{{proposition}}[[{counters["prop"]}]][{t.group(7) or ""}]'); continue
    if t.group(8) is not None:
        lab = t.group(8)
        if lab.startswith('fig:'): labels[lab] = ('Figure', str(counters['fig']))
        elif lab.startswith('tab:'): labels[lab] = ('Table', str(counters['tab']))
        elif lab.startswith('prop:'): labels[lab] = ('Proposition', str(counters['prop']))
        elif lab.startswith('eq:'): counters['eq'] += 1; labels[lab] = ('Equation', str(counters['eq']))
        elif lab.startswith('app:') or lab.startswith('sec:'): labels[lab] = ('Appendix' if appendix else 'Section', sec_num())
        parts.append(f'<span id="{lab}"></span>'); continue
parts.append(body[pos:]); body = ''.join(parts)

def math(s):
    r = {r'\hat{n}_\theta': 'n̂<sub>θ</sub>', r'\hat{n}_j': 'n̂<sub>j</sub>', r'\hat{n}_{j_1}': 'n̂<sub>j1</sub>', r'\hat{n}_{j_m}': 'n̂<sub>jm</sub>', r'\hat{n}': 'n̂', r'\oplus': ' ⊕ ', r'\log': 'log', r'\min_k': 'min<sub>k</sub>', r'\min': 'min', r'\theta': 'θ', r'\dots': '…', r'\ddagger': '‡', r'\tau_T': 'τ<sub>T</sub>', r'\tau': 'τ', r'\sigma': 'σ', r'\subseteq': ' ⊆ ', r'\beta': 'β', r'\gamma': 'γ', r'\phi_j': 'φ<sub>j</sub>', r'\phi': 'φ', r'\in': ' ∈ ', r'\mathbb{R}': 'ℝ', r'\leq': ' ≤ ', r'\geq': ' ≥ ', r'\times': ' × ', r'\pm': ' ± ', r'\cdot': ' · ', r'\sim': '~', r'\log_\gamma': 'log<sub>γ</sub>', r'\{': '{', r'\}': '}', r'\,': ' ', r'\alpha': 'α', r'\mathcal{O}': '𝒪', r'\mathcal{Z}': '𝒵', r'\rho_j': 'ρ<sub>j</sub>', r'\rho': 'ρ', r'\to': ' → ', r'\subset': ' ⊂ ', r'\bigcup_j': '∪<sub>j</sub>', r'\cup': ' ∪ ', r'\operatorname{cl}_{(\min,+)}': 'cl<sub>(min,+)</sub>', r'\text{bridges}': 'bridges', r'\Big(': '(', r'\Big)': ')', r'\;': ' ', r'\infty': '∞'}
    for k, v in sorted(r.items(), key=lambda kv: -len(kv[0])): s = s.replace(k, v)
    s = re.sub(r'\^\{([^}]*)\}', r'<sup>\1</sup>', s); s = re.sub(r'\^(\w)', r'<sup>\1</sup>', s); s = re.sub(r'_\{([^}]*)\}', r'<sub>\1</sub>', s); s = re.sub(r'_(\w)', r'<sub>\1</sub>', s)
    return f'<i>{s}</i>'
def cite(m):
    kind = m.group(1); keys = [k.strip() for k in m.group(2).split(',')]; items = []
    for k in keys:
        b = bib.get(k); items.append((f'{b["short"]} ({b["year"]})' if kind == 'citet' else f'{b["short"]}, {b["year"]}') if b else k)
    return ('; '.join(items)) if kind == 'citet' else '(' + '; '.join(items) + ')'
def cref(m):
    labs = [l.strip() for l in m.group(1).split(',')]; r = []
    for l in labs:
        kind, n = labels.get(l, ('??', l)); r.append(f'<a href="#{l}">{kind} {n}</a>')
    return ', '.join(r)
def tabular(s):
    s = re.sub(r'\\(toprule|midrule|bottomrule)', '', s); s = re.sub(r'\\cmidrule\(lr\)\{[^}]*\}', '', s); s = re.sub(r'\\setlength\{[^}]*\}\{[^}]*\}', '', s)
    rows = [r.strip() for r in s.split('\\\\') if r.strip()]; h = ['<table>']
    for i, r in enumerate(rows):
        cells = []
        for c in r.split('&'):
            c = c.strip(); span = 1; mc = re.match(r'\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$', c, re.S)
            if mc: span = int(mc.group(1)); c = mc.group(2)
            c = re.sub(r'\\multirow\{\d+\}\{\*\}\{(.*?)\}', r'\1', c); cells.append(f'<td colspan="{span}">{c}</td>' if span > 1 else f'<td>{c}</td>')
        h.append('<tr class="hdr">' + ''.join(cells) + '</tr>' if i == 0 else '<tr>' + ''.join(cells) + '</tr>')
    return '\n'.join(h) + '</table>'
def floatenv(m):
    env, num, inner = m.group(1), m.group(2), m.group(3); wide = env.endswith('*') or appendix_now(m.start())
    ci = inner.find('\\caption{'); caption = ''
    if ci >= 0:
        i = ci + len('\\caption{'); depth = 1
        while depth: depth += {'{': 1, '}': -1}.get(inner[i], 0); i += 1
        caption = inner[ci + len('\\caption{'):i - 1]
    img = re.search(r'\\includegraphics\[[^\]]*\]\{(.*?)\}', inner); tab = re.search(r'\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}', inner, re.S)
    lab = re.search(r'<span id="([^"]*)"></span>', inner); idattr = f' id="{lab.group(1)}"' if lab else ''
    if img:
        return f'<figure class="{"wide" if wide else ""}"{idattr}><img src="../{img.group(1).replace(".pdf", ".png")}"><figcaption><b>Figure {num}.</b> {caption}</figcaption></figure>'
    return f'<figure class="tbl {"wide" if wide else ""}"{idattr}><figcaption><b>Table {num}.</b> {caption}</figcaption>{tabular(tab.group(1))}</figure>'
app_pos = body.find('<h2 id="app:perseed">')
def appendix_now(p): return app_pos >= 0 and p > app_pos
body = re.sub(r'\\begin\{(figure\*?|table\*?)\}\[\[(\d+)\]\](?:\[[^\]]*\])?(.*?)\\end\{\1\}', floatenv, body, flags=re.S)
body = re.sub(r'\\begin\{proposition\}\[\[(\d+)\]\]\[(.*?)\](.*?)\\end\{proposition\}', lambda m: f'<div class="prop"><b>Remark {m.group(1)}' + (f' ({m.group(2)})' if m.group(2) else '') + f'.</b> <i>{m.group(3).strip()}</i></div>', body, flags=re.S)
body = re.sub(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', r'<div class="abstract"><b>Abstract</b>\1</div>', body, flags=re.S)
body = re.sub(r'\\paragraph\{(.*?)\}', r'<p class="para"><b>\1</b> ', body)
body = re.sub(r'\\(citep|citet|cite)\{([^}]*)\}', cite, body); body = re.sub(r'\\[cC]ref\{([^}]*)\}', cref, body)
body = re.sub(r'\\ref\{([^}]*)\}', lambda m: labels.get(m.group(1), ('', m.group(1)))[1], body); body = body.replace('\\quad', '&emsp;').replace('\\dagger', '†')
def eqn(m):
    inner = m.group(1); sp = re.search(r'<span id="[^"]*"></span>', inner); inner = re.sub(r'<span id="[^"]*"></span>', '', inner)
    return (sp.group(0) if sp else '') + '<div style="text-align:center;margin:0.6em 0">' + math(inner.strip()) + '&nbsp;&nbsp;(1)</div>'
body = re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}', eqn, body, flags=re.S)
body = re.sub(r'\$([^$]+)\$', lambda m: math(m.group(1)), body)
for cmd, tag in [('textbf', 'b'), ('emph', 'i'), ('textit', 'i'), ('texttt', 'code')]:
    for _ in range(3): body = re.sub(r'\\' + cmd + r'\{([^{}]*)\}', rf'<{tag}>\1</{tag}>', body)
body = re.sub(r'\\(bibliography|bibliographystyle)\{[^}]*\}', '', body); body = re.sub(r'\\(newpage|onecolumn|appendix|centering|small|footnotesize)\b', '', body)
body = body.replace('\\%', '%').replace('\\_', '_').replace('\\&', '&amp;').replace('~', '&nbsp;').replace('``', '“').replace("''", '”').replace('---', '—').replace('--', '–').replace('\\,', ' ')
body = re.sub(r'\n\s*\n', '</p>\n<p>', body); body = '<p>' + body + '</p>'
body = body.replace('<p>\n<h', '\n<h').replace('</h2></p>', '</h2>').replace('</h3></p>', '</h3>')
refs = sorted(bib.values(), key=lambda b: (b['short'].split()[0], b['year']))
reflist = '<h2>References</h2><ol class="refs">' + ''.join(f'<li>{b["authors"]} ({b["year"]}). {b["title"]}. <i>{b["venue"]}</i>.' + (f' [{b["note"]}]' if b['note'] else '') + '</li>' for b in refs) + '</ol>'
ai = body.find('<h2 id="app:perseed">'); main, app = (body[:ai], body[ai:]) if ai > 0 else (body, '')
css = """@page{size:letter;margin:0.75in 0.75in 0.8in 0.75in} body{font-family:'Times New Roman',Times,serif;font-size:10pt;line-height:1.22;color:#000;margin:0}
h1{font-size:15pt;text-align:center;margin:0 0 4pt} .authors{text-align:center;font-size:10pt;margin-bottom:10pt} .two{column-count:2;column-gap:0.25in} h2{font-size:12pt;margin:10pt 0 4pt;break-after:avoid} h3{font-size:10.5pt;margin:8pt 0 3pt;break-after:avoid}
p{margin:0 0 5pt;text-align:justify} .abstract{font-size:9.5pt;margin:0 0.25in 8pt;text-align:justify} .abstract b{display:block;text-align:center;margin-bottom:3pt} .para{margin-top:4pt}
figure{margin:6pt 0;break-inside:avoid} figure.wide{column-span:all} figure img{width:100%} figcaption{font-size:8.5pt;text-align:justify;margin-top:2pt} figure.tbl figcaption{margin-bottom:3pt}
table{border-collapse:collapse;font-size:7.8pt;margin:0 auto;width:100%} td{padding:1.2pt 3pt;text-align:center;border:0} tr.hdr td{border-top:1px solid #000;border-bottom:0.6px solid #000;font-weight:normal} tr:last-child td{border-bottom:1px solid #000} td:first-child{text-align:left}
.prop{margin:5pt 0;text-align:justify} code{font-family:Menlo,Consolas,monospace;font-size:8.5pt} .refs{font-size:8.5pt;padding-left:14pt} .refs li{margin-bottom:2pt;text-align:left} a{color:#000;text-decoration:none} .appendix{margin-top:12pt}"""
doc = f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{css}</style></head><body><h1>{title}</h1><div class="authors">Anonymous authors. Draft of 19 December 2026, rendered without TeX; final typesetting with the ICML style file.</div><div class="two">{main}{reflist}</div><div class="appendix">{app}</div></body></html>'
open(f'{B}/fawm_paper.html', 'w').write(doc)
r = subprocess.run(['google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox', f'--print-to-pdf={B}/fawm_paper.pdf', '--no-pdf-header-footer', f'file://{B}/fawm_paper.html'], capture_output=True, text=True, timeout=120)
print('pdf:', os.path.getsize(f'{B}/fawm_paper.pdf') if os.path.exists(f'{B}/fawm_paper.pdf') else r.stderr[-500:]); print('unresolved labels:', [l for l in re.findall(r'\\[cC]ref\{([^}]*)\}', body)], 'leftover commands:', sorted(set(re.findall(r'\\[a-zA-Z]+', main + app)))[:30])
