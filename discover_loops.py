"""Propose loop constraints from RGB only. Executed inside the timed VGGT path."""
import cv2
import numpy as np


def find_loop_pairs(folder, filenames, interval=5, top=12):
    detector = cv2.ORB_create(nfeatures=850, fastThreshold=12)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    rows = []
    cv2.setNumThreads(2)
    for index in range(0, len(filenames), interval):
        image = cv2.imread(str(folder / filenames[index]), cv2.IMREAD_GRAYSCALE)
        keypoints, descriptors = detector.detectAndCompute(image, None)
        thumb = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        thumb -= thumb.mean()
        thumb /= max(np.linalg.norm(thumb), 1e-8)
        rows.append((index, thumb, np.asarray([p.pt for p in keypoints]), descriptors))
    thumbnails = np.stack([r[1] for r in rows])
    similarities = thumbnails @ thumbnails.T
    proposals = set()
    for i, (index, _, _, _) in enumerate(rows):
        eligible = [j for j in np.argsort(-similarities[i]) if abs(rows[j][0]-index) >= 80][:6]
        proposals.update((min(i, j), max(i, j)) for j in eligible)
    candidates = []
    for i, j in sorted(proposals):
        a, _, ka, da = rows[i]
        b, _, kb, db = rows[j]
        if da is None or db is None:
            continue
        pairs = matcher.knnMatch(da, db, k=2)
        good = [m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance < 0.78*n.distance]
        if len(good) < 30:
            continue
        xa = ka[[m.queryIdx for m in good]]
        xb = kb[[m.trainIdx for m in good]]
        _, inliers = cv2.findFundamentalMat(xa, xb, cv2.FM_RANSAC, 1.5, .999, 2000)
        count = int(inliers.sum()) if inliers is not None else 0
        if count >= 28:
            candidates.append((count, a, b))
    keep = []
    for count, a, b in sorted(candidates, reverse=True):
        if any(max(abs(a-c), abs(b-d)) < 17 for _,c,d in keep):
            continue
        keep.append((count, a, b))
        if len(keep) == top:
            break
    return keep
