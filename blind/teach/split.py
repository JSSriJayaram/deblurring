import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
exec(open('text_demo.py').read().split("R={3")[0])
R={3:22.5,9:69.5,15:110}
def ringpx(r,z=3.83): per=2*np.pi*r/z; return 1024*SC/per   # radius in fft pixels
def save(n): plt.savefig(f'steps/{n}.png',bbox_inches='tight',dpi=130); plt.close()
img={L:load(L,'02_blurred_raw') for L in (3,9,15)}; sh=load(9,'01_gt_sharp')
# 1 photos
f,ax=plt.subplots(1,4,figsize=(18,4.2))
for a,(t,im) in zip(ax,[('SHARP (in focus)',sh)]+[(f'Level {L} blurred\nblur disk radius ≈ {R[L]:.0f} px',img[L]) for L in (3,9,15)]):
    a.imshow(im,cmap='gray'); a.set_title(t,fontsize=14); a.axis('off')
save('1_photos')
# 2 sharp + spectrum
f,ax=plt.subplots(1,2,figsize=(14,6)); ax[0].imshow(sh,cmap='gray'); ax[0].set_title('Sharp text photo',fontsize=14); ax[0].axis('off')
P=spec(sh); ax[1].imshow(np.log(P[312:712,312:712]+1e-6),cmap='inferno'); ax[1].axis('off')
ax[1].set_title('Its frequency picture: smooth glow, NO rings',fontsize=14)
ax[1].annotate('CENTRE = wide stripes\n(whole lines, page shading)',(200,200),(20,40),color='w',fontsize=12,arrowprops=dict(color='w'))
ax[1].annotate('EDGE = thin stripes\n(sharp letter edges)\nstill bright → detail present',(370,200),(215,330),color='w',fontsize=12,arrowprops=dict(color='w'))
save('2_sharp_frequency')
# 3,4,5 each level: photo + zoomed spectrum with rings marked
for L in (3,9,15):
    f,ax=plt.subplots(1,2,figsize=(14,6)); ax[0].imshow(img[L],cmap='gray'); ax[0].set_title(f'Level {L} blurred photo',fontsize=14); ax[0].axis('off')
    Pb=spec(img[L]); h=200 if L==3 else 100; c=512
    ax[1].imshow(np.log(Pb[c-h:c+h,c-h:c+h]+1e-6),cmap='inferno'); ax[1].axis('off')
    for j,z in enumerate((3.83,7.02)):
        rr=ringpx(R[L],z)
        if rr<h: ax[1].add_patch(Circle((h,h),rr,fill=False,ec='cyan',ls='--',lw=1.8)); ax[1].text(h+rr*0.72,h-rr*0.72,f'hole {j+1}',color='cyan',fontsize=13,weight='bold')
    ax[1].set_title(f'Level {L} frequency picture (zoomed)\ncyan = where a r={R[L]:.0f} px disk deletes stripes',fontsize=13)
    save(f'{ {3:3,9:4,15:5}[L]}_level{L}_frequency')
# 6 level 9 vs 15 side by side same zoom
f,ax=plt.subplots(1,2,figsize=(14,7))
for a,L in zip(ax,(9,15)):
    Pb=spec(img[L]); a.imshow(np.log(Pb[412:612,412:612]+1e-6),cmap='inferno'); rr=ringpx(R[L]); a.add_patch(Circle((100,100),rr,fill=False,ec='cyan',lw=2,ls='--'))
    a.set_title(f'Level {L}: first hole ring radius = {rr:.0f} (r ≈ {R[L]:.0f} px)',fontsize=14); a.axis('off')
save('6_level9_vs_level15')
# 7 curve level 9 only, annotated
k=np.arange(1,140); per=1024/k*SC
def curve(L): c=gaussian_filter((radial(spec(img[L]))/np.maximum(radial(spec(load(L,'01_gt_sharp'))),1e-12))[1:140],1.0); return c/c[:3].max()
c9=curve(9); f,a=plt.subplots(figsize=(14,6)); a.semilogy(per,c9,'tab:red',lw=2.5); a.set_xscale('log'); a.set_xlim(1200,30); a.set_ylim(1e-4,3)
for p,t in [(600,'SURVIVE'),(2*np.pi*69.5/3.83,'HOLE 1'),(2*np.pi*69.5/5.14,'faint'),(2*np.pi*69.5/7.02,'HOLE 2'),(2*np.pi*69.5/8.42,'fainter')]:
    i=np.argmin(abs(per-p)); a.annotate(t,(per[i],c9[i]),(per[i],c9[i]*6),ha='center',fontsize=13,weight='bold',color='green' if t=='SURVIVE' else ('red' if 'HOLE' in t else 'darkorange'),arrowprops=dict(arrowstyle='->'))
a.set_xlabel('stripe period in camera pixels  (left = WIDE  →  right = THIN)',fontsize=12); a.set_ylabel('how much survives (blurred ÷ sharp)',fontsize=12)
a.set_title('Level 9 text photo: how much of each stripe width survived the blur',fontsize=14); save('7_level9_curve')
# 8 all three
f,a=plt.subplots(figsize=(14,6))
for L,cl in [(3,'tab:blue'),(9,'tab:red'),(15,'tab:purple')]:
    c=curve(L); a.semilogy(per,c,cl,lw=2.5,label=f'level {L} (r≈{R[L]:.0f})'); p=2*np.pi*R[L]/3.83; a.axvline(p,color=cl,ls=':'); a.text(p,1.5,f'hole 1\n{p:.0f}px',color=cl,ha='center',fontsize=11)
a.set_xscale('log'); a.set_xlim(1200,30); a.set_ylim(1e-4,4); a.legend(fontsize=12,loc='lower left')
a.set_xlabel('stripe period in camera pixels  (left = WIDE  →  right = THIN)',fontsize=12); a.set_ylabel('how much survives',fontsize=12)
a.set_title('Bigger blur → first hole at WIDER stripes   (hole period ≈ 1.64 × radius)',fontsize=14); save('8_all_levels_curve')
