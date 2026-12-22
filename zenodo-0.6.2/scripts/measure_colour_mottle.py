"""Colour mottle and luminance streaks of the sky in three M31 runs (tile_compile v0.6.2 Zenodo bundle).

Runs: raw master dark + sensor pattern ("dark+pat"), no dark ("nodark"), dark_scale ("scaled").
A common sky mask (objects of every run, border) on 8x8 median-binned images; three scales:
  mid  = blur3 - blur25 (about 24-200 px), vert = 1x15 smoothing of mid (streaks along the drift),
  big  = blur25 - blur101 (about 200-800 px)
of L, R-G and B-G. Each run is divided by its star flux relative to the first run (about 1,700
matched stars outside the galaxy), so a different overall scale does not count as less noise.
Values printed relative to the first run, for the linear stack and the stretched (HMS) image.
Other runs: python measure_colour_mottle.py NAME=OUTPUTS_DIR/ ... (the first is the reference);
the sensor-pattern comparison of the paper is
  before=/media/tc_500/m31x_20261220_224629/outputs/ after=/media/tc_500/m31x_coarse2_20261221_211404/outputs/
The last line is JSON with the absolute values (star-flux normalised) and the ratios.
"""
import json, sys
import numpy as np, cv2
from astropy.io import fits
runs={"dark+pat":"/media/tc_500/m31x_coarse2_20261221_211404/outputs/","nodark":"/media/tc_ssd/tc_runs/m31x_nodark_20261222_105718/outputs/","scaled":"/media/tc_500/m31x_darkscale_20261222_140222/outputs/"}
if len(sys.argv)>1: runs=dict(a.split("=",1) for a in sys.argv[1:])
result={"runs":runs,"images":{}}
k=8
def phot(L):
    g=cv2.GaussianBlur(L,(0,0),2); bg=cv2.resize(cv2.medianBlur(cv2.resize(L,None,fx=0.125,fy=0.125,interpolation=cv2.INTER_AREA),5),(L.shape[1],L.shape[0]))
    e=g-bg; s=1.4826*np.median(np.abs(e-np.median(e))); mx=(e==cv2.dilate(e,np.ones((25,25))))&(e>30*s)
    ys,xs=np.nonzero(mx); out=[]; H,W=L.shape; yy,xx=np.mgrid[-20:21,-20:21]; r=np.hypot(yy,xx)
    for y,x in zip(ys,xs):
        if 40<y<H-40 and 40<x<W-40 and np.hypot(y-1285,x-1993)>450:
            p_=L[y-20:y+21,x-20:x+21]; b=np.median(p_[(r>14)&(r<20)]); out.append((x,y,(p_[r<=9]-b).sum()))
    return np.array(out)
D={}; masks=[]
for name in ("stacked_rgb.fits","stacked_rgb_hms.fits"):
    for t,p in runs.items():
        d=fits.getdata(p+name).astype(np.float32)[:,3:3+2304,2:2+3920]; D[(name,t)]=d
Hc,Wc=2304,3920; hh,ww=Hc//k,Wc//k
def binmed(x): return np.median(x.reshape(hh,k,ww,k).transpose(0,2,1,3).reshape(hh,ww,k*k),axis=2)
for t in runs:
    d=D[("stacked_rgb.fits",t)]; L=0.25*d[0]+0.5*d[1]+0.25*d[2]; Lb=binmed(L); lo=cv2.blur(Lb,(41,41)); s0=1.4826*np.median(np.abs(Lb-lo-np.median(Lb-lo)))
    masks.append(cv2.dilate(((cv2.blur(Lb,(5,5))-np.median(Lb))>4*s0).astype(np.uint8),np.ones((9,9),np.uint8))>0)
obj=np.any(masks,axis=0); obj[:25]=True; obj[-25:]=True; obj[:,:25]=True; obj[:,-25:]=True
w=(~obj).astype(np.float32); sel=(~obj)&(cv2.blur(w,(15,15))>0.7)
def nb(x,kx,ky): return cv2.blur(x*w,(kx,ky))/np.maximum(cv2.blur(w,(kx,ky)),1e-3)
for name in ("stacked_rgb.fits","stacked_rgb_hms.fits"):
    base=None; ref=None
    print(name)
    for t in runs:
        d=D[(name,t)]; L=0.25*d[0]+0.5*d[1]+0.25*d[2]
        st=phot(L)
        if ref is None: ref=st; fr=1.0
        else:
            Dm=np.hypot(st[:,None,0]-ref[None,:,0],st[:,None,1]-ref[None,:,1]); idx=Dm.argmin(1); ok=Dm.min(1)<6
            fa=ref[idx[ok],2]; fb=st[ok,2]; s2=(fa>np.percentile(fa,30))&(fa<np.percentile(fa,95)); fr=np.median(fb[s2]/fa[s2])
        vals=[]
        for cn,x in (("L",L),("R-G",d[0]-d[1]),("B-G",d[2]-d[1])):
            b=binmed(x); b=b-np.median(b[~obj]); b=np.where(obj,0,b)
            mid=nb(b,3,3)-nb(b,25,25); vert=nb(mid,1,15); big=nb(b,25,25)-nb(b,101,101)
            vals+= [mid[sel].std()/fr,vert[sel].std()/fr,big[sel].std()/fr]
        vals=np.array(vals)
        if base is None: base=vals
        keys=[f"{c} {sc}" for c in ("L","R-G","B-G") for sc in ("mid","vert","big")]
        result["images"].setdefault(name,{})[t]={"starflux":float(fr),"std":dict(zip(keys,map(float,vals))),"ratio":dict(zip(keys,map(float,vals/base)))}
        print(f"  {t:10s} starflux {fr:.3f} | L mid {vals[0]/base[0]:.3f} vert {vals[1]/base[1]:.3f} big {vals[2]/base[2]:.3f} | R-G mid {vals[3]/base[3]:.3f} vert {vals[4]/base[4]:.3f} big {vals[5]/base[5]:.3f} | B-G mid {vals[6]/base[6]:.3f} vert {vals[7]/base[7]:.3f} big {vals[8]/base[8]:.3f}")
print(json.dumps(result))
