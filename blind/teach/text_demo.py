import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter
B='/Users/apple/Documents/final/HDC_review_results/09_internals/level_%02d/%s.png'
SC=2360/966  # figure pixels -> real camera pixels
def load(L,n):
    a=np.asarray(Image.open(B%(L,n)).convert('L')).astype(float)/255
    return a[42:636,17:983]
def spec(a):
    a=a-gaussian_filter(a,25)            # remove page shading
    w=np.outer(np.hanning(a.shape[0]),np.hanning(a.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2(a*w,(1024,1024))))**2
def radial(P):
    c=512; y,x=np.mgrid[:1024,:1024]; r=np.hypot(y-c,x-c).astype(int)
    return np.bincount(r.ravel(),P.ravel())/np.maximum(np.bincount(r.ravel()),1)
R={3:22.5,9:69.5,15:110}; Ls=[3,9,15]; col={3:'tab:blue',9:'tab:red',15:'tab:purple'}
fig=plt.figure(figsize=(17,17),dpi=110); g=fig.add_gridspec(4,4,hspace=.35,wspace=.15,height_ratios=[1,1,1,1.3])
s=load(9,'01_gt_sharp'); ax=fig.add_subplot(g[0,0]); ax.imshow(s,cmap='gray'); ax.set_title('SHARP text (level 9 sample)'); ax.axis('off')
ax=fig.add_subplot(g[1,0]); P=spec(s); ax.imshow(np.log(P[312:712,312:712]+1e-6),cmap='inferno'); ax.set_title('its frequency picture\n(centre = wide stripes, edge = thin)'); ax.axis('off')
ax=fig.add_subplot(g[2,0]); ax.axis('off'); ax.text(0,.5,"How to read row 2:\n• each point = one stripe pattern\n• distance from centre = how THIN\n• brightness = how much of it\n   is in the photo\n\nSharp text has stripes of ALL\nwidths → smooth glow, no rings",fontsize=12,va='center')
curves={}
for i,L in enumerate(Ls):
    b=load(L,'02_blurred_raw'); sh=load(L,'01_gt_sharp')
    ax=fig.add_subplot(g[0,i+1]); ax.imshow(b,cmap='gray'); ax.set_title(f'REAL level {L} blurred photo\n(disk radius ≈ {R[L]:.0f} px)'); ax.axis('off')
    Pb=spec(b); ax=fig.add_subplot(g[1,i+1]); ax.imshow(np.log(Pb[312:712,312:712]+1e-6),cmap='inferno'); ax.set_title(f'level {L} frequency picture\nDARK RINGS = deleted stripe widths'); ax.axis('off')
    rat=radial(Pb)/np.maximum(radial(spec(sh)),1e-12); curves[L]=rat
    ax=fig.add_subplot(g[2,i+1]); z=np.log(Pb[412:612,412:612]+1e-6); ax.imshow(z,cmap='inferno'); ax.set_title('zoom into the centre'); ax.axis('off')
ax=fig.add_subplot(g[3,:]); k=np.arange(1,140); per=1024/k*SC
for L in Ls:
    c=gaussian_filter(curves[L][1:140],1.0); c=c/c[:3].max()
    ax.semilogy(per,c,col[L],lw=2.2,label=f'level {L}: blurred ÷ sharp')
    for j,z in enumerate((3.83,7.02,10.17)):
        p=2*np.pi*R[L]/z; ax.axvline(p,color=col[L],ls=':',lw=1.2)
        if j==0: ax.text(p,1.3,f'hole 1\nL{L}\n{p:.0f}px',color=col[L],ha='center',fontsize=9)
ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlim(1200,25); ax.set_ylim(1e-4,3)
ax.set_xlabel('stripe period in REAL camera pixels   (left = WIDE stripes  →  right = THIN stripes)',fontsize=12)
ax.set_ylabel('how much of that stripe width survives',fontsize=12)
ax.set_title('Measured from the real text photos: survive → HOLE → faint → HOLE → fainter.  Bigger blur → holes at WIDER stripes',fontsize=13)
ax.legend(loc='lower left',fontsize=11)
plt.savefig('text_frequency_holes.png',bbox_inches='tight')
