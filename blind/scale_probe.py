import sys, numpy as np, torch, torch.nn.functional as F
sys.path[:0]=['lib','pack']; import universal as U, blindpsf as B, ocr_lib as O
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/Users/apple/Documents/final/HDC_review_results/01_sample43_times_all_levels'
L=lambda p:np.asarray(Image.open(p),np.float32)/255
net=U.load('out_univ2/universal_unet.pt'); ocr=O.load('pack/crnn_robust.pt','crnn')
lv=[3,5,7,9,12,15]; pf,pP=B.sharp_prior([L(f'{D}/level_{l:02d}/1_gt_sharp.png').astype(float) for l in [0,1,2,4]])
fig,ax=plt.subplots(len(lv),4,figsize=(20,3.1*len(lv)))
for i,l in enumerate(lv):
    b=L(f'{D}/level_{l:02d}/2_blurred_input.png'); r=B.estimate_radius(b.astype(float),pf,pP)[0]
    tr=' '.join(open(f'{D}/level_{l:02d}/true_text.txt').read().split()); ax[i,0].imshow(b,cmap='gray'); ax[i,0].set_title(f'L{l} r={r:.0f} {tr}',fontsize=9)
    for j,f in enumerate([1,4,6]):
        t=torch.from_numpy(b)[None,None]; t=F.interpolate(t,scale_factor=1/f,mode='area') if f>1 else t
        o=U.restore(net,t,r/f); o=F.interpolate(o,size=b.shape,mode='bilinear')[0,0].numpy(); ink=np.clip(np.median(o)-o,0,None)
        try: rd=' '.join(O.read(ocr,ink).split())
        except Exception as e: rd='-'
        ax[i,j+1].imshow(o,cmap='gray',vmin=0,vmax=1); ax[i,j+1].set_title(f'/{f}: {rd}',fontsize=9); print(l,f,'| true',tr,'| read',rd,flush=True)
for a in ax.flat: a.axis('off')
plt.tight_layout(); plt.savefig('scale_probe.png',dpi=55)
