"""Locate wrists without using any saved annotations or frame identities."""
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from studio_backdrop.model_adapters import poses

def wrists(rgb, model, arms):
    h,w=rgb.shape[:2]
    ratio=min(1,960/max(h,w))
    proxy=cv.resize(rgb,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
    people=poses(proxy.astype('f')/255,SimpleNamespace(model_path=model,device='cpu'))
    hands=[]
    for box,points in people or []:
        for wrist,elbow in [(9,7),(10,8)]:
            x,y,c=points[wrist]
            if c<.28:continue
            arm=(points[wrist,:2]-points[elbow,:2])/ratio
            if arms is not None and points[elbow,2]>.45 and c>.45:
                arms.append(np.rint(points[[wrist,elbow],:2]/ratio).astype(int).tolist())
            pt=points[wrist,:2]/ratio+arm*.19
            hands.append(tuple(map(int,np.rint(pt))))
    return sorted(hands)


def locate(rgb, model, vision):
    arms=[]
    points=[]
    h,w=rgb.shape[:2]

    for x,y in wrists(rgb, model, arms):
        for factor in (1,1.85):
            radius=round(max(h,w)*.096*factor)
            left,top=max(0,x-radius),max(0,y-radius)
            crop=rgb[top:y+radius,left:x+radius]
            if not crop.size:continue
            candidates=vision.request('hands',crop.astype('f')/255)
            if not candidates:continue
            detected=min(candidates,key=lambda a:np.linalg.norm(a[0]+[left,top]-[x,y]))
            u,v=detected.mean(axis=0)+[left,top]
            if 0<=u<w and 0<=v<h and np.hypot(u-x,v-y)<radius and all(np.hypot(u-i,v-j)>.32*radius for i,j in points):
                points.append((round(u),round(v)))
                break
    return sorted(points), arms
