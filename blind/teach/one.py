import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
exec(open('same.py').read().split("ims={L")[0])
def ringpx(r,z=3.83): return 1024*SC/(2*np.pi*r/z)
def why(ax,r,per,ang,title):
    n=int(max(7*r,2.2*per)); n+=n%2; y,x=(np.mgrid[:n*4,:n*4]/4-n/2); t=np.deg2rad(ang); u=x*np.cos(t)+y*np.sin(t)
    st=(np.cos(2*np.pi*u/per)>0).astype(float); ax.imshow(st,cmap='gray',extent=[-n/2,n/2,n/2,-n/2])
    ins=np.hypot(x,y)<=r; frac=st[ins].mean()
    ax.plot(0,0,'r+',ms=12)
    ax.add_patch(Circle((0,0),r,fill=False,ec='red',lw=3)); ax.set_title(f'{title}\ninside red disk: {100*frac:.0f}% white, {100-100*frac:.0f}% black',fontsize=12); ax.axis('off')
def level(L,fn,h,extra=''):
    r=RAD[L]; b=blur(r); P=np.log(spec(b)+1e-6); c=512; Z=P[c-h:c+h,c-h:c+h]
    f=plt.figure(figsize=(20,13)); g=f.add_gridspec(2,4,hspace=.3)
    a=f.add_subplot(g[0,0]); a.imshow(b,cmap='gray',vmin=0,vmax=1); a.set_title(f'LEVEL {L} photo (disk radius {r} px)',fontsize=14); a.axis('off')
    a=f.add_subplot(g[0,1]); a.imshow(Z,cmap='inferno'); a.set_title('frequency picture — look first\n(no marks)',fontsize=14); a.axis('off')
    a=f.add_subplot(g[0,2]); a.imshow(Z,cmap='inferno'); a.axis('off'); a.set_title('same picture — HOLES marked',fontsize=14); leg=[]
    for j,(z,cl) in enumerate([(3.83,'cyan'),(7.02,'lime'),(10.17,'yellow')]):
        rr=ringpx(r,z)
        if rr<h*0.98:
            a.add_patch(Circle((h,h),rr,fill=False,ec=cl,lw=2.2,ls='--'))
            a.text(h+rr*.71,h-rr*.71,str(j+1),color=cl,fontsize=16,weight='bold',ha='center',va='center',bbox=dict(fc='k',ec=cl,boxstyle='circle'))
            leg.append((cl,f'ring {j+1}: stripes of {2*np.pi*r/z:.0f} px DELETED'))
        else:
            leg.append((cl,f'ring {j+1} ({2*np.pi*r/z:.1f} px stripes): too thin, off the picture'))
    for i,(cl,t) in enumerate(leg): a.text(0,2*h+20+i*h*.16,t,color='k',fontsize=11,weight='bold',va='top',bbox=dict(fc=cl,alpha=.6))
    a=f.add_subplot(g[0,3]); a.axis('off'); a.text(0,.5,extra,fontsize=13,va='center',wrap=True)
    hp=2*np.pi*r/3.83
    why(f.add_subplot(g[1,0]),r,6*r,0,'WIDE stripes vs this disk')
    why(f.add_subplot(g[1,1]),r,hp,0,f'stripes of {hp:.0f} px (hole 1)')
    why(f.add_subplot(g[1,2]),r,hp,45,f'same {hp:.0f} px, tilted 45°')
    why(f.add_subplot(g[1,3]),r,hp,100,f'same {hp:.0f} px, tilted 100°')
    plt.savefig(f'one/{fn}.png',bbox_inches='tight',dpi=110); plt.close()
level(9,'level09_rings',150,"WHY A CIRCLE?\n\nBottom row: put the level-9 disk\non stripes.\n• Wide stripes: disk mostly one\n  colour → stripes SURVIVE.\n• 114 px stripes: disk is ~half\n  white, half black at EVERY spot\n  → everything turns the same grey\n  → those stripes are DELETED.\n• Tilt the stripes any way: the disk\n  is round, so it still cancels.\n\nIn the frequency picture,\ndirection = angle, width = distance.\n'114 px deleted in ALL directions'\n= all points at one distance\n= a DARK CIRCLE.")
level(0,'level00_rings',512,"LEVEL 0: WHERE IS THE RING?\n\nThe disk is tiny (3.5 px), so only\nvery THIN stripes (~6 px) cancel.\nThin = FAR from the centre.\n\nSo ring 1 sits near the EDGE of\nthe frequency picture. Look at the\nunmarked picture: the faint DARK\nBANDS on the left and right, and\nabove/below the glow. That is ring 1.\n\nRings 2 and 3 (3 px, 2 px stripes)\nare finer than the photo can hold,\nso they are off the picture.\n\nOnly one faint ring near the noise\n= hardest level to measure exactly\n(our largest error was at L0-2).")
