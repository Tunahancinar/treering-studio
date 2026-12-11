"""Learned ring selector for TreeRing Studio (axis-profile model).

Usage:
    from learned_rings import detect_rings_learned
    pos_mm = detect_rings_learned(img_bgr, p_start, p_end, px_per_mm)

p_start is the 0 mm end of the transect (pixel coordinates), p_end the other end.
Returns ring positions in mm measured from p_start. Trained on expert-marked rings (see README).
"""
import os, numpy as np, cv2, joblib
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
PX = 41.44          # strip resolution, px per mm
_STEP = 0.05
_M = None
def _model():
    global _M
    if _M is None:
        _M = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ring_selector.joblib'))
    return _M
def _straighten(img, a, b, half_w, L0, L1, zoom):
    a = np.array(a, np.float32); b = np.array(b, np.float32); u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]])
    ls = np.arange(L0, L1, 1.0 / zoom); ws = np.arange(-half_w, half_w, 1.0 / zoom)
    S, Wg = np.meshgrid(ls, ws, indexing='ij')
    X = a[0] + S * u[0] + Wg * n[0]; Y = a[1] + S * u[1] + Wg * n[1]
    return cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
def axis_profile(img, a, b, ppm, max_mm=None):
    """3-channel (gray, saturation, Lab-a) profile along the transect on a 0.05 mm grid."""
    L = float(np.linalg.norm(np.array(b, float) - np.array(a, float)))
    Lmm = L / ppm if max_mm is None else min(L / ppm, max_mm)
    hw = 6.4 * ppm; Z = 6.0; f = PX / (ppm * Z)
    st = _straighten(img, a, b, hw, 0, Lmm * ppm, Z)
    H = int(round(st.shape[0] * f)); st = cv2.resize(st, (531, H), interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY).astype(float)
    s = cv2.cvtColor(st, cv2.COLOR_BGR2HSV).astype(float)[:, :, 1]
    la = cv2.cvtColor(st, cv2.COLOR_BGR2LAB).astype(float)[:, :, 1]
    rows = np.stack([x[:, 215:315].mean(1) for x in (g, s, la)])
    n = int(Lmm / _STEP) + 1; out = np.zeros((3, n)); cnt = np.zeros(n)
    idx = np.round((np.arange(H) / PX) / _STEP).astype(int)
    for i, j in enumerate(idx):
        if j < n: out[:, j] += rows[:, i]; cnt[j] += 1
    return out / np.maximum(cnt, 1)
def _features(P, W):
    pad = np.pad(P, ((0, 0), (W, W)), mode='edge'); X = []
    for i in range(P.shape[1]):
        w = pad[:, i:i + 2 * W + 1]; w = w - w.mean(1, keepdims=True); w = w / (w.std(1, keepdims=True) + 1e-6); X.append(w.ravel())
    return np.array(X)
def ring_scores(img, a, b, ppm, max_mm=None):
    m = _model(); P = axis_profile(img, a, b, ppm, max_mm)
    s = m['model'].predict_proba(_features(P, m['win']))[:, 1]
    return np.arange(len(s)) * m['step'], s
def detect_rings_learned(img, a, b, ppm, max_mm=None, thr=None, dist=None):
    m = _model(); x, s = ring_scores(img, a, b, ppm, max_mm)
    s = gaussian_filter1d(s, 2)
    pk, _ = find_peaks(s, height=m['thr'] if thr is None else thr, distance=max(1, int((m['dist'] if dist is None else dist) / m['step'])))
    return x[pk]
