import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import convolve
D=np.load('../out_check/calib.npz'); S=4
R={5:38.5/S,9:69.5/S,15:110/S}  # photos stored 4x reduced
def kernel_from_dot(L):
    from scipy.ndimage import median_filter, uniform_filter
    b=D[f'blur_PSF_{L}'].astype(float); m=np.zeros_like(b,bool); m[40:-40,60:-60]=1
    d=median_filter(b,size=81)-b; d[~m]=0
    cy,cx=np.unravel_index(np.argmax(uniform_filter(d,9)),d.shape); h=int(R[L]*1.6)+4
    k=d[cy-h:cy+h+1,cx-h:cx+h+1].copy(); k[k<0.2*k.max()]=0; return k/k.sum(), d
fig=plt.figure(figsize=(16,15),dpi=110); g=fig.add_gridspec(4,5,hspace=.45,wspace=.25)
# Row 1: real dot photos
for i,L in enumerate([5,9,15]):
    ax=fig.add_subplot(g[0,i]); b=D[f'blur_PSF_{L}'].astype(float); ax.imshow(b,cmap='gray'); ax.set_title(f'REAL level {L} photo of a tiny dot\n(dot became a disk, r≈{R[L]*S:.0f} px)'); ax.axis('off')
ax=fig.add_subplot(g[0,3]); ax.imshow(D['sharp_PSF_9'].astype(float),cmap='gray'); ax.set_title('same dot, SHARP camera'); ax.axis('off')
k9,_=kernel_from_dot(9); ax=fig.add_subplot(g[0,4]); ax.imshow(k9,cmap='magma'); ax.set_title('level 9 kernel cut from\nthe real dot photo'); ax.axis('off')
# Row 2+3: stripes of different widths blurred with the REAL level-9 kernel
r=R[9]; periods=[('WIDE stripes',8*r,'SURVIVE'),('',1.64*r,'VANISH (hole 1)'),('',2.2*r/1.64*1.0*1.0+0 if False else 1.2*r,'FAINT comes back'),('',0.9*r,'VANISH (hole 2)'),('THIN',0.62*r,'FAINTER')]
# exact zero periods for disk: 2πr/3.83=1.64r, 2πr/7.02=0.895r ; between peaks at 2πr/5.14=1.22r, 2πr/8.42=0.746r
periods=[(8*r,'WIDE: survive'),(1.64*r,'VANISH (hole 1)'),(1.22*r,'faint comes back'),(0.895*r,'VANISH (hole 2)'),(0.746*r,'even fainter')]
x=np.arange(400)
for i,(p,lab) in enumerate(periods):
    st=(np.sin(2*np.pi*x/p)>0).astype(float); img=np.tile(st,(200,1)); img=np.pad(img,60,mode='wrap')
    bl=convolve(img,k9,mode='wrap')[60:-60,60:-60]
    a=fig.add_subplot(g[1,i]); a.imshow(img[60:-60,60:-60][:,:240],cmap='gray',vmin=0,vmax=1); a.set_title(f'stripes period {p*S:.0f} px\n(before blur)'); a.axis('off')
    a=fig.add_subplot(g[2,i]); a.imshow(bl[:,:240],cmap='gray',vmin=0,vmax=1); c=bl[100,20:380].std()/st.std()
    a.set_title(f'after REAL level-9 blur\n{lab}  (contrast {100*c:.0f}%)',color='green' if c>.3 else ('red' if c<.06 else 'orange')); a.axis('off')
# Row 4: contrast vs stripe frequency for levels 5, 9, 15 (from the real kernels)
ax=fig.add_subplot(g[3,:]); f=np.linspace(0.002,0.09,400)
for L,col in [(5,'tab:blue'),(9,'tab:red'),(15,'tab:purple')]:
    k,_=kernel_from_dot(L); K=np.abs(np.fft.fftshift(np.fft.fft2(k,(512,512)))); c=256
    fr=np.fft.fftshift(np.fft.fftfreq(512)); yy,xx=np.mgrid[:512,:512]; rr=np.hypot(yy-c,xx-c)/512
    prof=[K[(rr>=a-.001)&(rr<a+.001)].mean() for a in f*S]; ax.plot(f,prof/np.max(prof),col,lw=2,label=f'level {L} (real kernel)')
    for z in (3.83,7.02): fz=z/(2*np.pi*R[L]*S); ax.axvline(fz,color=col,ls=':',lw=1)
ax.set_xlabel('stripe frequency  (1 / stripe period in px)   →  left = wide stripes,  right = thin stripes'); ax.set_ylabel('how much survives')
ax.set_title('Frequency picture: dips to ~0 are the HOLES. Bigger blur (level 15) → holes move LEFT (to wider stripes)'); ax.legend(); ax.set_ylim(0,1.05)
plt.savefig('frequency_holes_level9.png',bbox_inches='tight')
