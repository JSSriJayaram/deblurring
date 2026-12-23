import json,glob,re,numpy as np
for f in glob.glob('out_univ3/*.log'):
    t=''.join(x['data'] for x in json.load(open(f)));print('\n'.join(l for l in t.splitlines() if re.search('VAL|forms|invoice images|rror|DONE|done|initial',l))[-1300:])
d=json.load(open('out_univ3/universal.json'))
for n in ('unseen_fonts','funsd_test','invoices'):
    print(n,len(set(r['id'] for r in d[n])))
    for r in sorted(set(x['r'] for x in d[n])):
        g=[x for x in d[n] if x['r']==r];print('  r',r,{k:round(float(np.mean([x[k] for x in g])),3) for k in g[0] if k not in('id','r')})
