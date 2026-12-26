import re
P='/home/shubhamp/next_work/docs/paper/'; S='/tmp/claude-1006/s/378244525968/scratchpad/'
o=open(P+'backup_2026-12-25/main.tex').read(); b=open(S+'body.tex').read()
pre=o[:o.index('\\begin{abstract}')]; post=o[o.index('\\bibliography{refs}'):]
pre=pre.replace('\\input{gen/numbers_hops}','\\input{gen/numbers_hops}\n\\input{gen/numbers_twofail}')
pre=re.sub(r'%% 2026-12-24: rewritten.*\n',"%% 2026-12-25: body rewritten for readability around the two failures (dead ends, false edges); the previous body is in backup_2026-12-25/.\n",pre)
for k in ('FALSEEDGE','HOPCONTROL','MIXED','DOORS'):
    try: v=open(S+f'txt_{k}.tex').read().strip()
    except FileNotFoundError: v='\\textcolor{red}{[pending]}'
    b=b.replace(f'@@{k}@@',v)
open(P+'main.tex','w').write(pre+b+'\n'+post)
