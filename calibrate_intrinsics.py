"""Offline Camera 1 intrinsics from raw photographs of a printed checkerboard.
Use same camera, lens/focus, image size and browser capture profile as app.py.
"""
import argparse, glob, json
from pathlib import Path
import cv2
import numpy as np
from vision.fixed_camera import atomic_json

def main():
    p=argparse.ArgumentParser(); p.add_argument('--images',required=True,help='Glob pattern in quotes'); p.add_argument('--cols',type=int,required=True,help='Inner corners across'); p.add_argument('--rows',type=int,required=True); p.add_argument('--square-mm',type=float,required=True); p.add_argument('--output',default='calibration_v7/camera1_intrinsics.json'); a=p.parse_args()
    if min(a.cols,a.rows)<3 or a.square_mm<=0: p.error('Invalid checkerboard geometry')
    obj=np.zeros((a.cols*a.rows,3),np.float32); obj[:,:2]=np.mgrid[0:a.cols,0:a.rows].T.reshape(-1,2)*a.square_mm/1000
    objects=[]; images=[]; names=[]; size=None
    for path in sorted(glob.glob(a.images)):
        img=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        wh=img.shape[::-1]
        if size is not None and wh!=size: raise ValueError('Mixed image sizes')
        size=wh
        ok,pts=cv2.findChessboardCornersSB(img,(a.cols,a.rows))
        if ok: objects.append(obj.copy()); images.append(pts); names.append(path)
    if len(images)<12: raise ValueError(f'Need >=12 successful varied checkerboard views; got {len(images)}')
    rms,k,d,rv,tv=cv2.calibrateCamera(objects,images,size,None,None)
    errors=[]
    for o,i,r,t in zip(objects,images,rv,tv):
        pred,_=cv2.projectPoints(o,r,t,k,d); errors.append(float(np.sqrt(np.mean(np.sum((pred-i)**2,axis=2)))))
    data={'image_wh':list(size),'camera_matrix':k.tolist(),'dist_coeffs':d.tolist(),'rms_px':float(rms),'per_view_rms_px':errors,'images':names,'physical_validation_required':True}
    atomic_json(a.output,data); print(json.dumps({'output':a.output,'views':len(images),'rms_px':rms,'max_view_rms_px':max(errors)},indent=2))
if __name__=='__main__': main()
