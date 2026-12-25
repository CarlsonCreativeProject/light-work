"""Subpixel corrections for two different kinds of hand boundary."""
import numpy as np
import cv2 as cv

def refine(a, rgb, y, x, dx, dy, weight, scale):
    inside=rgb[y+dy,x+dx].astype('f')
    outside=rgb[y-dy,x-dx].astype('f')
    ink=rgb[y,x].astype('f')
    light=inside.mean(1)
    wall=outside.mean(1)
    diff=light-wall
    sat=lambda z:np.clip(z,0,1)
    warm=lambda v:v[:,0]-.5*(v[:,1]+v[:,2])
    chroma=warm(ink)
    base=warm(outside)
    old=a[y,x]
    # Mid-gray wall and bright fingers. The red channel often transitions
    # earlier than luminance, so using only chroma leaves a gray rim.
    gate=weight*sat((wall-85)/27)*sat((165-wall)/20)*sat((diff-18)/42)
    coverage=sat(((ink.mean(1)-wall)/np.maximum(diff,1)-.16)*1.42)
    trim=gate*np.minimum(coverage-old,0)*sat((1-old)*18)
    # A dark wall beside shadowed skin. Look for a gradual warm transition
    # outside the existing edge instead of moving the entire outline.
    tone=sat((chroma-base-10)/np.maximum(23,(warm(inside)-base)*.58))
    recover=weight*sat((86-wall)/27)*sat((warm(inside)-29)/15)*sat((diff-12)/25)
    recover*=sat((ink.mean(1)-wall-6)/14)*sat((160-diff)/40)*sat((wall-23)/15)
    extra=recover*np.maximum(tone-old,0)
    if not np.any(extra+abs(trim)>.01):return
    candidate=a.copy()
    candidate[y,x]+=extra+trim
    blur=cv.GaussianBlur(candidate,(0,0),max(.75,1.02*scale))
    target=sat((blur[y,x]-.5)*1.66+.5)
    # Keep fractional coverage at diagonal transitions. No new isolated dots.
    def confidence(weights):
        grid=np.zeros_like(a)
        grid[y,x]=weights
        return sat(cv.GaussianBlur(grid,(0,0),1.3)[y,x]*1.9)
    contour=cv.GaussianBlur(candidate,(0,0),max(.95,1.53*scale))
    rim=np.minimum(0,(sat((contour[y,x]-.535)*2.05+.5)-old)*confidence(gate))
    fill=np.maximum(0,.25*extra+.75*(target-old)*confidence(recover))
    delta=rim+fill
    a[y,x]=sat(old+np.clip(delta,-.6,.76))
