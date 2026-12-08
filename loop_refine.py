"""Close image loops using only RGB matches and VGGT geometry."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from scipy.sparse import lil_matrix
from discover_loops import find_loop_pairs


def similarity(src, dst):
    a, b = src-src.mean(0), dst-dst.mean(0)
    u, s, vt = np.linalg.svd(b.T@a)
    signs = np.array([1, 1, np.linalg.det(u@vt)])
    r = (u*signs)@vt
    scale = (s@signs)/np.sum(a*a)
    return scale, r, dst.mean(0) - scale*(r@src.mean(0))


def match_geometry(folder, names, a, b, centers, rotations, k, depths):
    sift = cv2.SIFT_create(nfeatures=1800)
    matcher = cv2.BFMatcher()
    points, desc = [], []
    for i in (a,b):
        im = cv2.imread(str(folder/names[i]),cv2.IMREAD_GRAYSCALE)
        kp,d = sift.detectAndCompute(im,None)
        points.append(np.float32([p.pt for p in kp]))
        desc.append(d)
    if any(d is None for d in desc):
        return None
    pairs = matcher.knnMatch(*desc,k=2)
    keep = [m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance < .80*n.distance]
    if len(keep)<30:
        return None
    im_pts = [points[0][[m.queryIdx for m in keep]],points[1][[m.trainIdx for m in keep]]]
    _, inliers = cv2.findFundamentalMat(*im_pts,cv2.FM_RANSAC,1.4,.999,4000)
    if inliers is None or inliers.sum()<25:
        return None
    xyz=[]
    for i,pixels in zip((a,b),im_pts):
        xy=pixels[inliers.ravel().astype(bool)]
        x,y=np.round(xy).astype(int).T
        depth=depths[i][y.clip(0,293),x.clip(0,517)].astype(np.float64)
        normalized=np.c_[xy,np.ones(len(xy))]@np.linalg.inv(k[i]).T
        xyz.append((normalized*depth[:,None])@rotations[i].T+centers[i])
    dst,src=xyz
    finite=(np.isfinite(src)&np.isfinite(dst)).all(axis=1)
    dst,src=dst[finite],src[finite]
    if len(src)<25:
        return None
    threshold=max(.015,.10*np.median(np.linalg.norm(dst-centers[a],axis=1)))
    rng=np.random.default_rng(42)
    best=np.zeros(len(src),dtype=bool)
    for _ in range(360):
        selected=rng.choice(len(src),5,replace=False)
        s,r,t=similarity(src[selected],dst[selected])
        valid=np.linalg.norm(s*src@r.T+t-dst,axis=1)<threshold
        if valid.sum()>best.sum():
            best=valid
    if best.sum()<24:
        return None
    s,r,t=similarity(src[best],dst[best])
    return s,r,t,int(best.sum())


def refine(folder,names,centers,orientations,k,depths,clouds,owners):
    loops=[]
    pairs=find_loop_pairs(folder,names,interval=3,top=16)
    for _,a,b in pairs:
        geometry=match_geometry(folder,names,a,b,centers,orientations,k,depths)
        if geometry is not None:
            loops.append((a,b,*geometry))
    print('Usable loop constraints:',[(a+1,b+1,count) for a,b,_,_,_,count in loops],flush=True)
    if not loops:
        return centers,orientations,clouds,[]
    knots=sorted(set([*range(0,len(names),16),len(names)-1,*[i for a,b,*_ in loops for i in (a,b)]]))
    by_frame={i:j for j,i in enumerate(knots)}
    origin=centers[knots]
    extent=np.linalg.norm(np.ptp(centers,axis=0))
    span=np.maximum(np.linalg.norm(np.diff(origin,axis=0),axis=1),extent/100)
    n=len(knots)

    def unpack(params):
        vals=np.concatenate([np.zeros((1,7)),params.reshape(n-1,7)])
        return vals[:,:3]*extent, Rotation.from_rotvec(vals[:,3:6]).as_matrix(), vals[:,6]

    def residual(params):
        delta,rot,logs=unpack(params)
        pos=origin+delta
        predicted=pos[:-1]+np.exp(logs[:-1,None])*np.einsum('nij,nj->ni',rot[:-1],np.diff(origin,axis=0))
        translation=(pos[1:]-predicted)/span[:,None]
        angle=Rotation.from_matrix(rot[:-1].transpose(0,2,1)@rot[1:]).as_rotvec()
        regular=np.column_stack((translation,2*angle,3*np.diff(logs)))
        corrections=[]
        for a,b,s,r,t,_ in loops:
            ia,ib=by_frame[a],by_frame[b]
            expected=pos[ia]+np.exp(logs[ia])*(rot[ia]@(s*r@centers[b]+t-centers[a]))
            loop_angle=Rotation.from_matrix(rot[ib].T@rot[ia]@r).as_rotvec()
            corrections.extend(14*(pos[ib]-expected)/extent)
            corrections.extend(2*loop_angle)
            corrections.append(2*(logs[ib]-logs[ia]-np.log(s)))
        return np.r_[regular.ravel(),corrections]

    edges=[(j,j+1) for j in range(n-1)]+[(by_frame[a],by_frame[b]) for a,b,*_ in loops]
    pattern=lil_matrix((7*len(edges),7*(n-1)),dtype=bool)
    for idx,(a,b) in enumerate(edges):
        for j in (a,b):
            if j:
                pattern[7*idx:7*idx+7,7*(j-1):7*j]=True
    solved=least_squares(residual,np.zeros(7*(n-1)),jac_sparsity=pattern.tocsr(),max_nfev=180)
    knot_d,knot_r,knot_s=unpack(solved.x)
    where=np.arange(len(centers))
    d=np.column_stack([np.interp(where,knots,knot_d[:,i]) for i in range(3)])
    r=Slerp(knots,Rotation.from_matrix(knot_r))(where).as_matrix()
    scale=np.exp(np.interp(where,knots,knot_s))
    moved=[(scale[o,None]*np.einsum('nij,nj->ni',r[o],p-centers[o])+centers[o]+d[o]).astype(np.float32)
           for p,o in zip(clouds,owners)]
    details=[{'frames':[a+1,b+1],'inliers':count,'relative_scale':s} for a,b,s,_,_,count in loops]
    print('Loop optimization cost:',solved.cost,flush=True)
    return centers+d,r@orientations,moved,details
