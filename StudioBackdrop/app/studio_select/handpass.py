"""Native-size correction limited to confirmed hand positions."""
import time
import cv2 as cv
import numpy as np
from .local import _refine_patch

def prepare():
    pass

def aperture(rgb,alpha,s):
    """Find long narrow neutral slots bracketed by warmer finger tissue."""
    color=cv.GaussianBlur(rgb.astype('f'),(0,0),.64)
    red,green,blue=cv.split(color)
    signal=red-.5*(green+blue)
    background=alpha<.02
    if background.sum()<100:return alpha
    neutral=np.median(signal[background])
    skin=(signal>neutral+23)&(alpha>.75)
    if skin.sum()<100:return alpha
    axis=np.zeros_like(background)
    for x,y in ((0,7),(7,0),(5,5),(-5,5)):
        delta=(round(y*s),round(x*s))
        axis |= np.roll(skin,delta,axis=(0,1))&np.roll(skin,(-delta[0],-delta[1]),axis=(0,1))
    inner=cv.erode((alpha>.74).astype('uint8'),None,iterations=max(2,round(4*s)))
    probe=(signal<neutral+19)&(inner>0)&axis&(abs(blue-green)<14)
    probe[:10]=probe[-10:]=False
    probe[:,:10]=probe[:,-10:]=False
    count,labels,stats,_=cv.connectedComponentsWithStats(probe.astype('uint8'))
    keep=np.zeros(count,'uint8')
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if max(w,h)<12*s or area<16*s*s:continue
        ys,xs=np.where(labels[y:y+h,x:x+w]==k)
        yy,xx=ys+y,xs+x
        if np.count_nonzero(signal[yy,xx]<neutral+10)<3:continue
        # Avoid punching round holes through highlights or nails.
        v=np.linalg.eigvalsh(np.cov([ys,xs]))
        if v[1]<6*v[0]:continue
        if np.median(green[yy,xx])>np.percentile(green[background],99)+14:continue
        keep[k]=1
    if not keep.any():return alpha
    support=cv.dilate(keep[labels],None)
    gap=np.clip((neutral+26-signal)/18,0,1)*support
    return np.minimum(alpha,1-cv.GaussianBlur(gap,(0,0),.7))

def patch(rgb,prior,distance,radius):
    # Dense foreground behind the fingers makes local backdrop inference unsafe.
    new=_refine_patch(rgb,prior,distance,radius)
    unchanged=new is prior
    if not unchanged and prior[distance<radius*.5].mean()>.78:return prior
    s=radius/190
    weight=np.clip((.96*radius-distance)/(.27*radius),0,1)
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY).astype('f')
    # In dark surroundings a chroma-only estimate can retain a strip of wall.
    bg=cv.erode((new<.03).astype('uint8'),None,iterations=2)
    near=cv.dilate(np.where(bg,gray,-1.),np.ones((15,15),'uint8'))
    light=cv.dilate(gray,np.ones((15,15),'uint8'))
    dark=(near>=0)&(near<60)&(light>near+85)
    limit=np.clip((gray-near-9)/np.maximum(35,(light-near)*.61),0,1)
    red,green,blue=cv.split(cv.GaussianBlur(rgb.astype("f"),(0,0),.74))
    warmth=red-.5*(green+blue)
    safe=np.clip((warmth-15)/14,0,1)
    new=np.where(dark,np.minimum(new,np.maximum(safe,limit)),new)
    # Follow continuous warm tone into partly lost fingertips.
    reach=cv.dilate((prior>.8).astype("uint8"),np.ones((61,61),"uint8"))
    new=np.maximum(new,reach*np.clip((warmth-16)/16,0,1))
    # Protect pale fabric on the subject side of a strong backdrop boundary.
    pale=(gray>155)&(warmth>5)&(prior>.96)
    new=np.where(pale,np.maximum(new,prior),new)
    neutral=(warmth<11)&(abs(blue-green)<10)
    bg=cv.dilate(np.where(prior<.03,gray,0),np.ones((111,111),"uint8"))
    if unchanged:
        # Only enclosed flat patches matching the bright sweep.
        keys=(neutral&(gray>160)&(abs(gray-bg)<10)&(prior>.8)).astype("uint8")
        count,labels,stats,_=cv.connectedComponentsWithStats(keys)
        keep=(stats[:,4]>160*s*s)&(stats[:,4]<3000*s*s)&(stats[:,2]>2*stats[:,3])
        keep[0]=False
        if not keep.any():return prior
        # Extend to the same sweep immediately outside the hand so the
        # inner and outer edges have the same response.
        seeds=keep[labels]|((prior<.08)&(gray>165)&neutral).astype("uint8")
        vicinity=cv.dilate(seeds,np.ones((9,9),"uint8"))
        clear=np.clip((gray-np.maximum(bg,165)+95+15*(warmth<5))/59,0,1)*vicinity
        clear*=np.clip((34-warmth)/20,0,1)
        clear=cv.GaussianBlur(clear,(0,0),1.05)
        new=prior*(1-np.clip((clear-.33)*1.65+.5,0,1))
        return prior+weight*(new-prior)
    preserve=(prior>.9)&(warmth<19)&(gray>140)
    band=cv.blur(preserve.astype("f"),(31,31))
    locked=cv.dilate((band>.16).astype("uint8"),np.ones((131,131),"uint8"))
    # Keep the original fit along broad pale shapes away from warm fingertips.
    tissue=cv.dilate((warmth>29).astype("uint8"),np.ones((29,29),"uint8"))
    new=np.where((locked>0)&(tissue==0),prior,new)
    darkest=cv.erode(gray,np.ones((19,19),"uint8"))
    black=(darkest<38)&(gray<115)&(light>180)&(cv.dilate(((prior<.2)&(gray<45)).astype("uint8"),np.ones((39,39),"uint8"))>0)
    cap=np.clip((gray-darkest-14)/np.maximum(30,(light-darkest)*.83),0,1)
    new=np.where(black,np.minimum(new,np.maximum(cap,np.clip((warmth-28)/20,0,1))),new)
    # Trace the dark sweep all the way through an occluded gap.
    _,regions=cv.connectedComponents(((gray<82)&(warmth<22)).astype("uint8"))
    exterior=np.unique(regions[(prior<.08)&(gray<56)])
    new[np.isin(regions,exterior[exterior>0])]=0
    near_black=cv.dilate(((gray<38)&(new<.1)).astype("uint8"),np.ones((11,11),"uint8"))
    new=np.where((near_black>0)&(light>175)&(gray<110)&(warmth<40),np.minimum(new,cap),new)
    # Follow a flat midtone through an open web.
    _,regions=cv.connectedComponents((neutral&(gray>82)&(gray<166)).astype('uint8'))
    exterior=np.unique(regions[(prior<.04)&(gray>90)&(gray<164)])
    new[np.isin(regions,exterior[exterior>0])]=0
    if locked.any():
        # When the pale region meets a nearly straight edge keep the
        # high-resolution prior. An open web stays near warm skin on both sides.
        core=cv.blur(((prior>.95)&(warmth<21)&(gray>135)).astype("f"),(51,51))
        core=cv.dilate((core>.73).astype("uint8"),np.ones((73,73),"uint8"))
        new=np.where((core>0)&((warmth>0)|(prior>.96)),prior,new)
        # Very thin neutral spaces near warm fingers should remain open.
        new=np.where((tissue>0)&(warmth<0)&(gray>165)&(prior<.94),np.minimum(new,.12),new)
    # A bright, neutral sweep can appear between two close warm edges.
    if np.any(prior<.04) and np.median(gray[prior<.04])>172:
        edges=(warmth>26)&(prior>.72)
        opposite=np.zeros_like(edges)
        for step in (5,10,16):
            for x,y in ((0,step),(step,0),(step,step),(step,-step)):
                opposite|=np.roll(edges,(x,y),(0,1))&np.roll(edges,(-x,-y),(0,1))
        open_gap=opposite&(gray>167)&(warmth<13)&(abs(blue-green)<13)&(abs(gray-bg)<13)
        _,parts=cv.connectedComponents(((warmth<18)&(abs(gray-bg)<27)).astype("uint8"))
        connected=np.unique(parts[(prior<.08)&(parts>0)])
        near_slot=cv.dilate(open_gap.astype("uint8"),np.ones((9,9),"uint8"))
        new=np.where((near_slot>0)&np.isin(parts,connected),0,new)
    # Regularize small steps while keeping the transition narrow.
    fit=cv.GaussianBlur(new,(0,0),max(.7,1.32*s))
    new=np.clip((fit-.53)*1.9+.5,0,1)
    new=aperture(rgb,new,s)
    return prior+weight*(new-prior)

def process(rgb,mask,centers):
    t=time.perf_counter()
    u=time.perf_counter()
    out=mask.copy()
    h,w=out.shape
    r=max(24,round(.0475*max(h,w)))
    for x,y in centers:
        if not (0 <= x < w and 0 <= y < h):continue
        x0,y0=max(0,x-r),max(0,y-r)
        crop=np.s_[y0:y+r+1,x0:x+r+1]
        a=out[crop].astype('f')/65535
        ys,xs=np.ogrid[:a.shape[0],:a.shape[1]]
        d=np.hypot(xs+x0-x,ys+y0-y).astype('f')
        result=patch(rgb[crop],a,d,r)
        out[crop]=np.rint(result.clip(0,1)*65535).astype('uint16')
    return out,dict(locate=u-t,polish=time.perf_counter()-u,centers=centers)
