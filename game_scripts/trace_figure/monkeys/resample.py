"""Resample the CC monkeys rendition straight from the full artwork, in one step.

The old images/CC monkeys rendition.jpg was upscaled and warped several times
(rend.py, lreg.py), which softened it. This keeps its registration (it is the
target for the fit) but samples 'Playfield Tropic Isle.jpg' once (Lanczos), and
also writes a flat-colour version (each pixel snapped to the nearest paint
colour, edges smoothed) that is easier to trace over in Inkscape.

Usage (from anywhere):  python3 resample.py <game folder>
Writes images/CC monkeys rendition sharp.jpg and images/CC monkeys rendition flat.png
(300 dpi, same size and origin as the SVG).
"""
import sys, os, cv2, numpy as np
from scipy.interpolate import RBFInterpolator
from PIL import Image
root = sys.argv[1]
R = cv2.imread(os.path.join(root, 'Playfield Tropic Isle.jpg'))
ref = cv2.imread(os.path.join(root, 'images', 'CC monkeys rendition.jpg')); h, w = ref.shape[:2]
s = R.shape[1] / 20.25                       # artwork px per inch
X0, Y0 = 5.68, 12.50                         # page origin on the board (in)

# 1. match the artwork to the old (registered) rendition crop
x0, y0 = int((X0 - .5) * s), int((Y0 - .5) * s); x1, y1 = int((X0 + 7.5) * s), int((Y0 + 5.5) * s)
sift = cv2.SIFT_create(20000); g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
k1, d1 = sift.detectAndCompute(g(R[y0:y1, x0:x1]), None)
k2, d2 = sift.detectAndCompute(g(cv2.resize(ref, None, fx=s/300, fy=s/300, interpolation=cv2.INTER_AREA)), None)
m = cv2.BFMatcher().knnMatch(d1, d2, k=2); good = [a for a, b in m if a.distance < .75 * b.distance]
p1 = np.float32([k1[a.queryIdx].pt for a in good]) + [x0, y0]
p2 = np.float32([k2[a.trainIdx].pt for a in good]) * 300 / s
H, mk = cv2.findHomography(p2, p1, cv2.RANSAC, 3.0)
d = p1 - cv2.perspectiveTransform(p2.reshape(-1, 1, 2), H).reshape(-1, 2)
ok = np.linalg.norm(d, axis=1) < 3
print('matches', len(good), 'inliers', int(ok.sum()), 'median residual (artwork px)', round(float(np.median(np.linalg.norm(d[ok], axis=1))), 2))
# homography + smooth correction (the old crop was fitted per monkey)
rbf = RBFInterpolator(p2[ok], d[ok], kernel='thin_plate_spline', smoothing=200, degree=1)
gy, gx = np.mgrid[0:h:16, 0:w:16]
c = rbf(np.c_[gx.ravel(), gy.ravel()].astype(float)).reshape(gy.shape + (2,))
c = np.dstack([cv2.resize(c[:, :, i].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) for i in range(2)])
Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
M = (cv2.perspectiveTransform(np.dstack([X, Y]).reshape(-1, 1, 2), H).reshape(h, w, 2) + c).astype(np.float32)
im = cv2.remap(R, M[:, :, 0], M[:, :, 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

# 2. flat colours: nearest paint colour per pixel, scores smoothed so edges are clean
refs = {'wood': ['c86a2e', 'b5551c', 'd9823f', 'a64e1e', 'e08a4a'], 'white': ['e4e6da', 'f4f4ee'], 'tan': ['e8ab8c', 'f0b898'],
        'red': ['bb281f', 'd23a2a'], 'green': ['007a4c', '0d6b45'], 'yellow': ['d2c559', 'dccd5c'],
        'black': ['030303', '221d17', '3a3028'], 'blue': ['3fa6d0', '2b8ab5']}
lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
hexlab = lambda hx: cv2.cvtColor(np.uint8([[[int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16)]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
S = np.array([cv2.GaussianBlur(np.exp(-np.min([((lab - hexlab(hx))**2).sum(2) for hx in v], 0) / (2 * 25.**2)), (0, 0), 1.2) for v in refs.values()])
L = S.argmax(0)
cols = []
for i, n in enumerate(refs):
    sel = (L == i) & (S.max(0) > .5)
    cols.append(np.median(im[sel], 0) if sel.any() else np.array([128, 128, 128]))
cols[list(refs).index('black')] = np.array([20, 20, 20])
flat = np.uint8(cols)[L]

out = lambda n: os.path.join(root, 'images', n)
Image.fromarray(im[:, :, ::-1]).save(out('CC monkeys rendition sharp.jpg'), quality=95, dpi=(300, 300))
Image.fromarray(flat[:, :, ::-1]).save(out('CC monkeys rendition flat.png'), dpi=(300, 300), optimize=True)
