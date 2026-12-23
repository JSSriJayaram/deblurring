# do any test texts or test photos also occur in the training photos (levels 10-15)?
import glob, re, hashlib, collections
n = lambda p: [''.join(l.split()) for l in open(p, errors='ignore') if l.strip()]
ok = lambda p: '/._' not in p and 'MACOSX' not in p
tr = [p for L in range(10, 16) for p in glob.glob(f'/kaggle/input/**/step{L}/*/CAM01/*sample_*.txt', recursive=True) if ok(p)]
te = [p for p in glob.glob('/kaggle/input/**/CAM01_focused/**/*sample_*.txt', recursive=True) if ok(p) and 10 <= int(re.search(r'Step_(\d+)_', p).group(1)) <= 15]
print('train texts', len(tr), 'test texts', len(te)); T = collections.defaultdict(list)
for p in tr:
    for l in n(p): T[l].append(p)
hit = [(p, l, T[l][0]) for p in te for l in n(p) if l in T]; print('test lines', sum(len(n(p)) for p in te), 'lines also in training:', len(hit)); print(hit[:5])
h = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
a = {h(p) for L in range(10, 16) for p in glob.glob(f'/kaggle/input/**/step{L}/*/CAM02/*.tif', recursive=True) if ok(p)}
b = [p for p in glob.glob('/kaggle/input/**/CAM02_blurred/**/*sample_*.tif', recursive=True) if ok(p)]; print('train blurred files', len(a), 'test', len(b), 'identical photos:', sum(h(p) in a for p in b))
