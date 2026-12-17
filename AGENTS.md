# Working on ItsGiving

ItsGiving is a Python reaction camera. It reads a webcam with OpenCV, detects
face, hand and body landmarks with MediaPipe, and composites a meme over the
preview. When available, pyvirtualcam sends the same composited frame to a
meeting app.

## Run and check

- Use Python 3.11 or 3.12. Install with `python -m pip install -r requirements.txt`
  in a virtual environment. Keep the MediaPipe, NumPy, OpenCV and protobuf
  constraints together. The repository pins them for macOS compatibility.
- Run `python its_giving_v2.py --no-vcam` for a webcam preview.
  Run `python its_giving_v2.py --calibrate` to record a neutral baseline.
- `its_giving.py` is the original fixed-threshold entry point.
  `its_giving_v2.py` is the calibrated entry point. Shared fixes should cover
  both where applicable.
- Start with `python -m py_compile its_giving.py its_giving_v2.py`
  and run any regression tests added for the change. Use synthetic inputs for
  headless tests. Record whether you also checked the webcam and virtual camera.

## Gestures and media

- `decide()` checks gestures in code order and returns the first match.
  `POSES` lists the reactions available to the display loop. In v2,
  `measure()`, `Z` and `FLOOR` govern expression thresholds, and `ARM`
  controls how many consecutive frames are required to trigger a gesture.
- Put reaction images in `assets/` using the pose ID as the filename stem.
  The loader supports JPEG, PNG and animated GIF. Test transparency, scaling
  and GIF timing where relevant.
- When adding a gesture, check its closest competing reactions as well as the
  intended trigger. Keep the preview mapping and README in sync.
- Keep personal calibration files, webcam captures and meeting footage local.
  Use media you have permission to redistribute.

Track work in GitHub Issues on `Adrian-LSY/itsgiving`. Target pull requests at
this fork unless the task explicitly calls for an upstream contribution.
