"""Display only: mark ONNX corner order without changing geometry or robot commands."""
import cv2
import numpy as np

NAMES = ('A0', 'A8', 'J0', 'J8')
RED = (255, 50, 50)  # RGB frame
BLUE = (40, 125, 220)


def highlight_a0(image, corners):
    p = np.asarray(corners, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError('Expected four finite corners')
    h, w = image.shape[:2]
    if (p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any():
        raise ValueError('Corners outside image')
    center = p.mean(axis=0)
    scale = max(.55, min(1.4, min(w, h) / 450))
    for i in (1, 2, 3, 0):
        point = p[i]
        uv = tuple(np.round(point).astype(int))
        is_a0 = i == 0
        color = RED if is_a0 else BLUE
        radius = max(5, int(scale * (17 if is_a0 else 8)))
        cv2.circle(image, uv, radius+2, (255,255,255), 5, cv2.LINE_AA)
        cv2.circle(image, uv, radius, color, 3, cv2.LINE_AA)
        vec = center-point
        vec /= max(np.linalg.norm(vec), 1)
        label = NAMES[i]
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = scale * (1.3 if is_a0 else .8)
        (tw, th), _ = cv2.getTextSize(label, font, fs, 2)
        offset = point + vec * (radius + max(tw,th)*.75 + 8)
        x = int(np.clip(offset[0]-tw/2, 3, max(3,w-tw-4)))
        y = int(np.clip(offset[1]+th/2, th+3, max(th+3,h-5)))
        if is_a0:
            end = tuple(np.round(point+vec*(radius+2)).astype(int))
            cv2.arrowedLine(image,(x+tw//2,y-th//2),end,RED,3,cv2.LINE_AA,tipLength=.25)
        cv2.rectangle(image,(x-3,y-th-3),(x+tw+3,y+4),(25,25,25),-1)
        cv2.putText(image,label,(x,y),font,fs,color,2,cv2.LINE_AA)
    return image


def locked_diagram(corners, image_wh):
    """Render a static schematic, same camera orientation, no live camera required."""
    p = np.asarray(corners, dtype=float)
    w,h = map(int,image_wh)
    if p.shape != (4,2) or not np.isfinite(p).all() or min(w,h)<=0:
        raise ValueError('Invalid locked corners')
    if (p<0).any() or (p[:,0]>=w).any() or (p[:,1]>=h).any():
        raise ValueError('Locked corners outside frame')
    factor=min(720/w,480/h)
    q=p*factor+30
    img=np.full((round(h*factor)+60,round(w*factor)+60,3), 235,np.uint8)
    poly=np.round(q[[0,1,3,2]]).astype(np.int32)
    cv2.fillConvexPoly(img,poly,(248,222,170),cv2.LINE_AA)
    cv2.polylines(img,[poly],True,(110,80,45),2,cv2.LINE_AA)
    homography=cv2.getPerspectiveTransform(np.float32([[0,0],[8,0],[0,9],[8,9]]),q.astype(np.float32))
    def line(a,b):
        ends=cv2.perspectiveTransform(np.float32([[a,b]]),homography)[0]
        x,y=np.round(ends).astype(int)
        cv2.line(img,tuple(x),tuple(y),(150,115,70),1,cv2.LINE_AA)
    for i in range(1,8):
        line((i,0),(i,9))
    for i in range(1,9):
        line((0,i),(8,i))
    return highlight_a0(img,q)
