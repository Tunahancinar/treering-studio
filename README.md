# TreeRing Studio

Semi-automatic ring boundary detection on smartphone photographs of increment cores.
Companion code of the manuscript "Semi-automatic tree-ring boundary detection from smartphone photographs of increment cores using a learned candidate selector" (Çınar and Özbayram).

## Contents
- The program files already in this repository (`main.py`, `app.py`, `profile_detection.py`, `skeleton_detection.py`, `ruler.py`, `exporter.py`, `utils.py`): Mode A profile detector, Mode B skeleton detector, SR preprocessing, ruler scale, export.
- `learned_rings.py` and `ring_selector.joblib`: the learned ring selector (logistic model, 183 profile features) trained on 25 core segments with 315 expert-marked rings.
- `cross_validation.py` (leave-one-photo-out validation), `bootstrap.py` (bootstrap over photographs), `expert_marks_and_profiles.json` (expert ring zones with axis profiles) and `baseline_detections.json` (candidate positions of the baseline detectors).

## Use of the selector
```python
import cv2
from learned_rings import detect_rings_learned
img = cv2.imread("core.jpg")
# a, b: clicked 0 mm end and far end of the transect (pixels), ppm: pixels per mm
positions_mm = detect_rings_learned(img, a, b, ppm, max_mm=45)
```

## Reproducing the evaluation
```
pip install numpy scipy scikit-learn
python cross_validation.py   # writes scores.json and prints Table 3 values
python bootstrap.py
```

## Limitations
The selector was trained on marks of one expert, restricted to clearly visible rings in the first 45 mm of each core. It reduces overcounting of candidates but still needs expert review. See the manuscript for details.

## License
MIT. Please cite the manuscript and the archived release (DOI to be added after archiving).
