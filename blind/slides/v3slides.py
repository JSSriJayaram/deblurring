import json, numpy as np
from pathlib import Path
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = Path('/Users/apple/Documents/final/blind'); D = B / 'slides'
def add(g):
    sl, tb, tx, pc, T, G = g['sl'], g['tb'], g['tx'], g['pc'], g['T'], g['G']
    u3 = json.load(open(B / 'out_univ3/universal.json')); ev = json.load(open(B / 'out_v3eval/universal.json'))
    hd = [l for l in ''.join(x['data'] for x in json.load(open(B / 'out_v3hdc/hdc2021-general-v3-hdc.log'))).splitlines() if ' HDC ' in l]
    sets = (('unseen_fonts', u3, 'Pages in fonts and a book never seen'), ('funsd_test', ev, 'Real scanned forms (FUNSD test)'), ('invoices', ev, 'Real invoices'))
    m = lambda rows, r, k: 100 * float(np.mean([x[k] for x in rows if x['r'] == r]))
    f, ax = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True)
    for a, (k, d, t) in zip(ax, sets):
        R = sorted(set(x['r'] for x in d[k])); a.plot(R, [m(d[k], r, 'cer_blur') for r in R], 'o--', color=G, label='blurred'); a.plot(R, [m(d[k], r, 'cer_net') for r in R], 'o-', color=T, lw=2.5, label='our output, radius estimated'); a.plot(R, [m(d[k], r, 'cer_net_true_r') for r in R], 's:', color='#C77700', label='our output, true radius given'); a.set_title(t, fontsize=13); a.set_xlabel('blur radius (px)'); a.set_ylim(0, 102)
    ax[0].set_ylabel('OCR character error (%)'); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.07)); f.tight_layout(); f.savefig(D / 'c_docs.png', dpi=170, bbox_inches='tight'); plt.close(f)
    s = sl('Other documents: one general model, trained without any HDC photo', 'This model was trained on computer-made pages and on real scanned forms from the FUNSD training set, blurred by computer. It is tested on forms and invoices it never saw. Lower is better here, because the chart shows error. The orange line shows what happens when the true radius is given: the gap to the green line is the cost of estimating the radius. Be honest: the scans were blurred by computer, not photographed out of focus.')
    pc(s, D / 'c_docs.png', .5, 1.55, 12.3)
    fu = lambda r, k: m(ev['funsd_test'], r, k); iv = lambda r, k: m(ev['invoices'], r, k)
    tx(s, [f"**Real forms, radius 6 px:** error {fu(6, 'cer_blur'):.0f}% blurred, {fu(6, 'cer_net'):.0f}% after deblurring. **Invoices, radius 4 px:** {iv(4, 'cer_blur'):.0f}% to {iv(4, 'cer_net'):.0f}%. The green line lies under the orange one: the estimated radius is as good as the true one.",
           '**The same model on HDC, shrunk 4x:** ' + ', '.join(f"L{l.split()[2]} {100 * float(l.split()[3]):.0f}%" for l in hd if int(l.split()[2]) in (0, 5, 8, 9, 12, 15)) + ' OCR accuracy.'], .6, 5.75, 12.2, 1.6, 17)
    return f"Scanned forms: error {fu(6, 'cer_blur'):.0f}% to {fu(6, 'cer_net'):.0f}% at radius 6 px; HDC levels 0-9 pass with no HDC training"
