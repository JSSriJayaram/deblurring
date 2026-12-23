import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from scipy.ndimage import uniform_filter, median_filter, zoom as zm
sys.path.insert(0,'../lib'); import blindpsf as BP
exec(open('text_demo.py').read().split("R={3")[0])
plt.rcParams.update({'font.size':13,'font.family':'Arial'})
O='deck/'; sv=lambda n: (plt.savefig(O+n,bbox_inches='tight',dpi=150),plt.close())
sh=load(9,'01_gt_sharp'); b9=load(9,'02_blurred_raw')
# ---- f1 pixels
from numpy.lib.stride_tricks import sliding_window_view as sw
st=sw(sh,(25,25))[::3,::3].std((-1,-2)); iy,ix=np.unravel_index(np.argmax(st),st.shape); Y,X=iy*3,ix*3; c=sh[Y:Y+25,X:X+25]; f,ax=plt.subplots(1,3,figsize=(17,5.8),gridspec_kw=dict(width_ratios=[1.6,1,1.25]))
ax[0].imshow(sh,cmap='gray',vmin=0,vmax=1); ax[0].add_patch(plt.Rectangle((X,Y),25,25,fill=False,ec='red',lw=2.5)); ax[0].set_title('INPUT: real sharp HDC photo'); ax[0].axis('off')
ax[1].imshow(c,cmap='gray',vmin=0,vmax=1); ax[1].set_title('zoom into the red box:\nlittle squares = pixels'); ax[1].axis('off')
s=c[4:16,6:18]; ax[2].imshow(s,cmap='gray',vmin=0,vmax=1)
for i in range(12):
    for j in range(12): ax[2].text(j,i,f'{s[i,j]:.1f}',ha='center',va='center',fontsize=8,color='red' if s[i,j]>.5 else 'yellow')
ax[2].set_title('OUTPUT: what the computer stores\n0 = black ink, 1 = white paper'); ax[2].axis('off'); sv('f1_pixels.png')
# ---- f2 blur
row=np.array([1,1,1,1,0,0,0,0,1,1,1,1],float); out=np.convolve(np.pad(row,1,mode='edge'),np.ones(3)/3,'valid')
f,ax=plt.subplots(2,1,figsize=(13,4.2))
for a,v,t in zip(ax,[row,out],['INPUT row (sharp edge: jumps 1 → 0)','OUTPUT row after averaging each pixel with its 2 neighbours (soft edge)']):
    a.imshow(v[None],cmap='gray',vmin=0,vmax=1,aspect='auto'); a.set_yticks([]); a.set_xticks([]); a.set_title(t)
    for j,x in enumerate(v): a.text(j,0,f'{x:.2f}'.rstrip('0').rstrip('.'),ha='center',va='center',color='red',fontsize=15,weight='bold')
plt.tight_layout(); sv('f2_row.png')
f,ax=plt.subplots(1,4,figsize=(18,3.6)); cr=sh[90:260,60:330]
for a,(w,t) in zip(ax,[(1,'INPUT: sharp'),(5,'average over 5×5 px'),(15,'average over 15×15 px'),(35,'average over 35×35 px')]):
    a.imshow(uniform_filter(cr,w) if w>1 else cr,cmap='gray',vmin=0,vmax=1); a.set_title(t); a.axis('off')
sv('f2_blur2d.png')
# ---- f3 cone + real dots
f,a=plt.subplots(figsize=(13,5.2)); a.axis('off'); a.set_xlim(0,13); a.set_ylim(-3,3)
a.plot(0.5,0,'ko',ms=9); a.text(0.5,-.5,'one ink dot\non paper',ha='center')
a.add_patch(Polygon([[4,-2],[4.3,-2],[4.3,2],[4,2]],fc='#9ecae1')); a.text(4.15,2.3,'round lens',ha='center')
for y in (-2,2): a.plot([0.5,4.15],[0,y],'orange',lw=1.5); a.plot([4.15,10],[y,0],'orange',lw=1.5); a.plot([10,12.5],[0,-y*2.5/5.85],'orange',lw=1,ls=':')
a.plot([10,10],[-2.4,2.4],'g',lw=3); a.text(10,2.55,'sensor HERE → sharp\n(light meets in one point)',ha='center',color='g')
a.plot([7.5,7.5],[-2.4,2.4],'r',lw=3); a.text(7.5,-2.8,'sensor HERE → out of focus',ha='center',color='r')
a.annotate('',(7.5,.85),(7.5,-.85),arrowprops=dict(arrowstyle='<->',color='r',lw=2)); a.text(7.7,0,'cut through the cone\n= a filled CIRCLE (disk)',color='r',va='center')
a.set_title('Why defocus blur is a disk: the sensor cuts the cone of light from the round lens'); sv('f3_cone.png')
Dc=np.load('../out_check/calib.npz')
def dot(L,cam='blur'):
    b=Dc[f'{cam}_PSF_{L}'].astype(float); m=np.zeros_like(b,bool); m[40:-40,60:-60]=1; d=median_filter(b,81)-b; d[~m]=0
    cy,cx=np.unravel_index(np.argmax(uniform_filter(d,9)),d.shape); return b[cy-45:cy+46,cx-45:cx+46]
f,ax=plt.subplots(1,5,figsize=(18,4))
for a,(L,cam,t) in zip(ax,[(9,'sharp','SHARP camera:\ndot stays a dot'),(3,'blur','level 3: small disk\n(r ≈ 22 px)'),(7,'blur','level 7 (r ≈ 53 px)'),(9,'blur','level 9 (r ≈ 70 px)'),(15,'blur','level 15: big disk\n(r ≈ 110 px)')]):
    a.imshow(dot(L,cam),cmap='gray'); a.set_title(t); a.axis('off')
f.suptitle('REAL HDC photos of ONE tiny dot (zoomed, same scale): the dot becomes a disk that grows with the level',y=1.05); sv('f3_dots.png')
# ---- f4 1D stripes with window 4
cases=[('WIDE (8 white, 8 black)',[1]*8+[0]*8,'SURVIVES'),('period 4 (1 1 0 0)',[1,1,0,0],'VANISHES = hole 1'),('period 3 (1 1 0)',[1,1,0],'FAINT comes back'),('period 2 (1 0)',[1,0],'VANISHES = hole 2')]
f,ax=plt.subplots(4,2,figsize=(17,7.5))
for k,(t,pat,res) in enumerate(cases):
    v=np.tile(pat,40)[:24].astype(float); o=np.array([v[i:i+4].mean() for i in range(len(v)-3)])
    for a,x,tt in [(ax[k,0],v,f'INPUT: {t}'),(ax[k,1],o,f'OUTPUT (average of 4 in a row): {res}')]:
        a.imshow(x[None],cmap='gray',vmin=0,vmax=1,aspect='auto'); a.set_xticks([]); a.set_yticks([]); a.set_title(tt,color='k' if a is ax[k,0] else ('green' if 'SURV' in res else 'red' if 'VAN' in res else 'darkorange'),fontsize=13)
        for j,y in enumerate(x): a.text(j,0,f'{y:.2f}'.rstrip('0').rstrip('.'),ha='center',va='center',color='red',fontsize=10,weight='bold')
plt.tight_layout(); sv('f4_stripes1d.png')
# ---- f6 radius fit on real level-9 photo
pr=[load(L,'01_gt_sharp') for L in (3,5,12,15)]; pf,pP=BP.sharp_prior(pr)
best,cur=BP.estimate_radius(b9,pf,pP,rmin=3,rmax=80,return_curve=True); r_hat=best[0]; cur=np.array(cur)
fr,P=BP.radial_power(b9); S=np.exp(np.interp(np.log(fr),np.log(pf),np.log(pP))); m=fr<.25; fr,P,S=fr[m],P[m],S[m]
def model(r):
    a=BP.disk_otf2(fr,r)*S; A=np.stack([a/P,1/P],1); (g,n),*_=np.linalg.lstsq(A,np.ones_like(P),rcond=None); return max(g,1e-12)*a+max(n,0)
f,ax=plt.subplots(1,3,figsize=(19,5))
ax[0].imshow(b9,cmap='gray'); ax[0].set_title('INPUT: one real level-9 photo\n(nothing else given)'); ax[0].axis('off')
per=SC/fr
ax[1].loglog(per,P,'k',lw=2,label='measured from the photo (circle-averaged)'); ax[1].loglog(per,S*P[0]/S[0],'tab:blue',ls='--',label='typical sharp text (prior)')
ax[1].invert_xaxis(); ax[1].set_xlabel('stripe period (camera px)   WIDE → THIN'); ax[1].set_ylabel('amount'); ax[1].legend(fontsize=10); ax[1].set_title('Step 2-3: the curve, and what sharp text\nwould look like')
ax[2].plot(cur[:,0]*SC,cur[:,1],'tab:red',lw=2); ax[2].axvline(r_hat*SC,color='g',ls='--'); ax[2].text(r_hat*SC,cur[:,1].max()*.9,f'  best r = {r_hat*SC:.0f} px\n  (true level 9 ≈ 69.5)',color='g',fontsize=13)
ax[2].set_xlabel('tried radius r (camera px)'); ax[2].set_ylabel('disagreement'); ax[2].set_title('Step 4 OUTPUT: try every r, keep the smallest error'); sv('f6_search.png')
f,ax=plt.subplots(1,3,figsize=(19,4.8),sharey=True)
for a,rr,t in zip(ax,[r_hat*0.7,r_hat,r_hat*1.3],['too SMALL','BEST','too BIG']):
    a.loglog(per,P,'k',lw=2,label='measured'); a.loglog(per,model(rr),'g' if t=='BEST' else 'r',lw=2,label=f'model with r = {rr*SC:.0f} px'); a.invert_xaxis(); a.set_title(f'{t}: r = {rr*SC:.0f} px'); a.legend(fontsize=10); a.set_xlabel('stripe period (px)  WIDE → THIN')
ax[0].set_ylabel('amount'); f.suptitle('Laying each guess on the real curve: only the right radius puts the dips in the right places',y=1.03); sv('f6_fits.png')
open(O+'r_hat.txt','w').write(f'{r_hat*SC:.1f}')
# ---- f9 zoom autocorr
def prof(img): p=(1-img[:,int(img.shape[1]*.2):int(img.shape[1]*.8)]).mean(1); p=p-p.mean(); a=np.correlate(p,p,'full')[len(p)-1:]; return a/a[0]
def first_peak(a):
    t=1+np.argmax(np.diff(a)>0); return t+np.argmax(a[t:t+int(len(a)*.6)])
H,W=b9.shape; big=zm(b9,1.5,order=1); y0=(big.shape[0]-H)//2; x0=(big.shape[1]-W)//2; crop=big[y0:y0+H,x0:x0+W]
f,ax=plt.subplots(2,3,figsize=(19,8.5),gridspec_kw=dict(width_ratios=[1,1,1.5])); gaps=[]
for k,(im,full,t) in enumerate([(b9,b9,'zoom 1.0×'),(crop,big,'zoom 1.5× (letters & gaps 1.5× bigger)')]):
    a=prof(full); pk=first_peak(a); gaps.append(pk*SC)
    ax[k,0].imshow(im,cmap='gray'); ax[k,0].set_title(f'INPUT: level-9 photo, {t}'); ax[k,0].axis('off')
    ax[k,1].imshow(np.minimum(im,np.roll(im,pk,0)),cmap='gray'); ax[k,1].set_title(f'copy slid down {pk*SC:.0f} px:\nline 1 lands exactly on line 2'); ax[k,1].axis('off')
    x=np.arange(len(a))*SC; ax[k,2].plot(x,a,'tab:red',lw=2); ax[k,2].axvline(pk*SC,color='g',ls='--')
    msg=f'  first peak = line gap = {pk*SC:.0f} px' + ('' if k==0 else f'\n  zoom = {pk*SC:.0f} / {gaps[0]:.0f} = {pk*SC/gaps[0]:.2f}×')
    ax[k,2].text(pk*SC,.75,msg,color='g',fontsize=14); ax[k,2].set_xlim(0,900); ax[k,2].set_xlabel('slide distance (px)'); ax[k,2].set_ylabel('match'); ax[k,2].set_title('OUTPUT: slide-and-compare (autocorrelation)')
plt.tight_layout(); sv('f9_zoom.png')
