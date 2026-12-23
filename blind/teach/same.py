import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.signal import fftconvolve
exec(open('text_demo.py').read().split("R={3")[0])
RAD={0:3.5,1:5.5,3:22.5,5:38.5,7:53,9:69.5,12:92,15:110}
sh=load(9,'01_gt_sharp'); H,W=sh.shape
def disk(r):
    n=int(np.ceil(r))+1; y,x=np.mgrid[-n:n+1,-n:n+1]; k=(np.hypot(y,x)<=r).astype(float); return k/k.sum()
def blur(r):
    rp=r/SC; p=int(rp)+5; a=np.pad(sh,p,mode='edge')
    return fftconvolve(a,disk(max(rp,0.5)),'same')[p:-p,p:-p]+np.random.default_rng(0).normal(0,.003,sh.shape)
k=np.arange(1,160); per=1024/k*SC; base=radial(spec(sh))
def curve(b): c=gaussian_filter((radial(spec(b))/np.maximum(base,1e-12))[1:160],1.0); return c/c[:3].max()
def ringpx(r,z=3.83): return 1024*SC/(2*np.pi*r/z)
ims={L:blur(r) for L,r in RAD.items()}
for L,r in RAD.items():
    b=ims[L]; f,ax=plt.subplots(1,3,figsize=(20,5.6),gridspec_kw=dict(width_ratios=[1.5,1,1.6]))
    ax[0].imshow(b,cmap='gray',vmin=0,vmax=1); ax[0].set_title(f'LEVEL {L}: same sharp text, blurred with a disk of radius {r} px',fontsize=13); ax[0].axis('off')
    h=230; c=512; Pb=spec(b); ax[1].imshow(np.log(Pb[c-h:c+h,c-h:c+h]+1e-6),cmap='inferno'); ax[1].axis('off')
    for j,z in enumerate((3.83,7.02)):
        rr=ringpx(r,z)
        if rr<h: ax[1].add_patch(Circle((h,h),rr,fill=False,ec='cyan',ls='--',lw=1.6)); ax[1].text(h+rr*.72,h-rr*.72,f'hole {j+1}',color='cyan',fontsize=12,weight='bold')
    ax[1].set_title('frequency picture (cyan = holes)',fontsize=13)
    cv=curve(b); ax[2].semilogy(per,cv,'tab:red',lw=2.3); ax[2].set_xscale('log'); ax[2].set_xlim(1200,14); ax[2].set_ylim(1e-4,3)
    hp=2*np.pi*r/3.83; ax[2].axvline(hp,color='k',ls=':'); ax[2].text(hp,1.4,f'hole 1 ≈ {hp:.0f} px',ha='center',fontsize=12,weight='bold')
    ax[2].set_xlabel('stripe period (px)   WIDE ← → THIN'); ax[2].set_ylabel('how much survives'); ax[2].set_title('survive → hole → faint → hole …',fontsize=13)
    plt.savefig(f'same/level_{L:02d}.png',bbox_inches='tight',dpi=120); plt.close()
# summary: photos grid + all curves
f,ax=plt.subplots(3,3,figsize=(18,11)); ax=ax.ravel(); ax[0].imshow(sh,cmap='gray'); ax[0].set_title('SHARP',fontsize=14); ax[0].axis('off')
for a,(L,r) in zip(ax[1:],RAD.items()): a.imshow(ims[L],cmap='gray',vmin=0,vmax=1); a.set_title(f'Level {L}  (r = {r} px)',fontsize=14); a.axis('off')
plt.savefig('same/0_all_levels_photos.png',bbox_inches='tight',dpi=110); plt.close()
f,a=plt.subplots(figsize=(15,6.5)); cm=plt.cm.viridis
for i,(L,r) in enumerate(RAD.items()):
    if L<3: continue
    col=cm(i/8); a.semilogy(per,curve(ims[L]),color=col,lw=2.2,label=f'level {L} (r={r})'); hp=2*np.pi*r/3.83; a.axvline(hp,color=col,ls=':')
a.set_xscale('log'); a.set_xlim(1200,14); a.set_ylim(1e-4,3); a.legend(fontsize=11,loc='lower left')
a.set_xlabel('stripe period (px)   WIDE ← → THIN',fontsize=12); a.set_ylabel('how much survives',fontsize=12)
a.set_title('Same text, every level: the first hole marches LEFT (to wider stripes) as the level goes up',fontsize=14)
plt.savefig('same/9_all_curves.png',bbox_inches='tight',dpi=120); plt.close()
