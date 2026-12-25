"""Subpixel alpha finishing for confirmed hands and exposed forearms."""
import time
import numpy as np
import cv2 as cv
from . import handpass

def finish(rgb,mask,hands,arms,*,fine=False):
    h,w=mask.shape
    scale=max(h,w)/4000
    if scale<.4:return
    radius=round(165*scale)
    def edge(rect,center=None,segment=None):
        x0,y0,x1,y1=rect
        sl=np.s_[max(y0,0):min(y1,h),max(x0,0):min(x1,w)]
        region=mask[sl]
        if min(region.shape)<30:return
        a=region.astype('f')/65535
        # Work only on pixels that straddle a confident silhouette.
        span=max(2,round(3*scale))
        band=(cv.dilate(a,None,iterations=span)>.95)&(cv.erode(a,None,iterations=span)<.05)
        band[:9]=band[-9:]=False
        band[:,:9]=band[:,-9:]=False
        y,x=np.nonzero(band)
        if not len(x):return
        px=x+max(x0,0)
        py=y+max(y0,0)
        arm=segment is not None
        if arm:
            (u,v),(ex,ey)=segment
            dx,dy=ex-u,ey-v
            t=((px-u)*dx+(py-v)*dy)/max(1,dx*dx+dy*dy)
            dist=np.hypot(px-u-t*dx,py-v-t*dy)/scale
            strength=np.clip((145-dist)/42,0,1)*np.clip(np.minimum(t+.04,1.06-t)*8,0,1)
            for hx,hy in hands:
                strength*=np.clip((np.hypot(px-hx,py-hy)/scale-116)/50,0,1)
        else:
            strength=np.clip((radius-np.hypot(px-center[0],py-center[1]))/(50*scale),0,1)
        active=strength>0
        x,y,strength=x[active],y[active],strength[active]
        if not len(x):return
        sigma=max(.95,(3.7 if arm else 1.45)*scale)
        field=cv.GaussianBlur(a,(0,0),sigma)
        gx=(field[y,x+1]-field[y,x-1])*.5
        gy=(field[y+1,x]-field[y-1,x])*.5
        norm=np.hypot(gx,gy)
        step=np.clip(5*scale,3,8)/np.maximum(norm,.001)
        dx=np.rint(gx*step).astype(int)
        dy=np.rint(gy*step).astype(int)
        image=rgb[sl]
        inside=image[y+dy,x+dx].astype('f')
        outside=image[y-dy,x-dx].astype('f')
        warm=inside[:,0]-inside[:,1:].mean(1)
        strength*=np.clip((warm-10)/14,0,1)*np.clip((36-np.ptp(outside,axis=1))/19,0,1)
        strength*=(a[y+dy,x+dx]>.97)&(a[y-dy,x-dx]<.03)
        if fine and not arm: support_weight=strength.copy()
        old=a[y,x]
        if arm:
            # Only smooth long, coherent edges. Preserve the transition width.
            strength*=np.clip((norm*sigma-.26)/.10,0,1)
            # Preserve fine hairs where neighboring backdrop samples vary.
            gray=cv.cvtColor(image,cv.COLOR_RGB2GRAY)
            kernel=np.ones((5,5),'uint8')
            spread=(cv.dilate(gray,kernel)-cv.erode(gray,kernel))[y-dy,x-dx]
            strength*=np.clip((31.-spread)/16,0,1)
            goal=np.clip((field[y,x]-.5)*sigma*1.24+.5,0,1)
            delta=np.clip(goal-old,-.34,.34)
        else:
            # Mixed edge pixels carry some dark background RGB. Limit their
            # coverage according to the local color transition.
            contrast=inside.mean(1)-outside.mean(1)
            strength*=np.clip((contrast-63)/55,0,1)*np.clip((96-outside.mean(1))/36,0,1)
            mix=(image[y,x].mean(1)-outside.mean(1))/np.maximum(contrast,1)
            goal=np.clip((mix-.29)*1.54,0,1)
            # Use neighboring estimates to prevent a single dark sample
            # from cutting a notch at a fold or at an overlapping finger.
            delta=np.clip(goal-old,-.72,0)
            corrected=a.copy()
            corrected[y,x]+=strength*delta
            smooth=cv.GaussianBlur(corrected,(0,0),max(.75,1.18*scale))
            limit=np.clip((smooth[y,x]-.51)*1.78+.5,0,1)
            delta=np.minimum(0,np.maximum(-.73,limit-old))
            support=np.zeros_like(a)
            support[y,x]=strength
            strength=np.minimum(1,cv.GaussianBlur(support,(0,0),1.3)[y,x]*1.65)
            strength*=np.clip((1.-old)*15,0,1)
        values=old+strength*delta
        if fine and not arm:
            a[y,x]=values
            from .fine import refine
            refine(a,image,y,x,dx,dy,support_weight,scale)
            values=a[y,x].astype('float64')
        region[y,x]=np.rint(values*65535).astype('uint16')
    for (x,y),(u,v) in arms:
        edge((min(x,u)-radius,min(y,v)-radius,max(x,u)+radius,max(y,v)+radius),segment=((x,y),(u,v)))
    for x,y in hands:
        edge((x-radius,y-radius,x+radius,y+radius),center=(x,y))

def process(rgb,mask,centers,*,fine=True):
    points,arms=centers
    out,stats=handpass.process(rgb,mask,points)
    start=time.perf_counter()
    finish(rgb,out,points,arms,fine=fine)
    stats.update(finish=time.perf_counter()-start,arms=arms)
    return out,stats
