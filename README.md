# Fight Detector

A small Python + OpenCV app that watches a webcam or video and flags fast back-and-forth motion (punching, shoving, grappling) as a likely fight.

It uses optical flow and a fixed formula, not a trained AI model. On a public CCTV fight dataset it gets **73% accuracy on clips it was never tuned on** (details below). Treat it as a demo or a first filter, not a safety system.

## Features

- Live webcam feed with an on-screen label: `Collecting...` (yellow), `normal (0.03)` (green) or `fight (0.09)` (red)
- Ignores steady motion such as people walking, running or cars passing, and cancels out camera pan and shake
- Works across resolutions (320×240 to 1080p) and frame rates (10 to 30 fps)
- Prints a timestamped alert, at most once every 10 seconds
- `evaluate.py` scores a labelled folder of clips and prints accuracy and a confusion matrix
- One dependency (`opencv-python`), no GPU, no model download, about 3 ms per frame on a desktop CPU

## Installation

You need Python 3 (tested with Python 3.13 and OpenCV 5.0). The live app also needs a webcam and a desktop session, because it opens a preview window.

```bash
git clone https://github.com/lakshmang007/fight-detector.git
cd fight-detector
pip install -r requirements.txt
```

## Quick start

```bash
python main.py
```

A window titled **Fight Detector** opens. Fast back-and-forth movement in front of the camera should turn the label red, with an alert like this in the terminal:

```text
[ALERT 2026-11-30 14:03:52] Fight likely detected! probability=0.09
```

Press **q**, or close the window, to quit.

## Usage

### Test on a labelled dataset

Put clips in two folders, `fight/` and `noFight/`, then run:

```bash
python evaluate.py path/to/dataset
```

It prints one line per clip, then accuracy, precision, recall and the confusion matrix. Add `--threshold 0.08` to try a different threshold.

### Score one video in your own code

```python
from model import THRESHOLD, score_video

score = score_video("clip.mp4")  # highest window score, or None if the clip is too short
print("fight" if score is not None and score >= THRESHOLD else "normal", score)
```

`score_video` raises `IOError` if the file can't be opened, so a wrong path is never mistaken for "no fight".

### Change the live settings

There are no command-line flags for the live app. Pass settings to `main()`:

```bash
python -c "from main import main; main(camera_index=1, prob_threshold=0.08)"
```

### Send real alerts

Alerts are a `print` in `notify_fight_detected()` in [main.py](main.py). Replace that line with your email, SMS or push code.

## Configuration

| Setting | Where | Default | What it does |
|---|---|---|---|
| `THRESHOLD` | [model.py](model.py) | `0.062` | Score at or above which a window counts as a fight. Chosen by cross-validation on the dataset below |
| `camera_index` | `main()` | `0` | Which camera OpenCV opens |
| `prob_threshold` | `main()` | `THRESHOLD` | Threshold used by the live app |
| `cooldown_sec` | `main()` | `10.0` | Minimum seconds between two alerts |
| `window_name` | `main()` | `"Fight Detector"` | Title of the preview window |
| `fps` | `MotionDetector()` | `30.0` | Frame rate of the source. `main()` and `score_video()` read it from the video |
| `width` | `MotionDetector()` | `160` | Frames are shrunk to this width (pixels) before analysis. Minimum 16 |
| `window_sec` | `MotionDetector()` | `0.5` | Length of the sliding window, capped at 15 frame pairs |
| `percentile` | `MotionDetector()` | `99` | Which percentile of the per-pixel score is used, so a fight filling 1% of the frame still counts |

Invalid `width`, `window_sec` or `percentile` values raise `ValueError`. There are no environment variables or config files.

## How it works

1. Each frame is shrunk to 160 pixels wide and turned grayscale, so every camera gives comparable numbers.
2. Dense optical flow (Farnebäck) measures how far each pixel moved since the last frame. The median flow is subtracted to cancel camera pan and shake.
3. Over the last 0.5 s, for each pixel it compares **path** (total distance moved) with **net** (how far it actually got). Walking has path ≈ net. Punching back and forth has a long path and a small net.
4. The 99th percentile of `path − net`, in frame-widths per second, is squashed into a 0–1 score. A score of 0.062 or more is a fight.

## Accuracy

Tested on the Kaggle [Fight/No fight Dataset](https://www.kaggle.com/datasets/afolabioluwatobi/fightno-fight-dataset): 300 surveillance clips, 150 fight and 150 no-fight, about 2 s each, MIT-licensed. 60 clips were set aside before any tuning and used only once for the final check.

| | Old frame-difference detector | This detector |
|---|---|---|
| Accuracy on the 60 held-out clips | 51.7% (55.0% with its best threshold) | **73.3%** |
| Fights caught (held-out) | 1 of 30 (17 of 30 with its best threshold) | 20 of 30 |
| False alarms (held-out) | 0 of 30 (14 of 30 with its best threshold) | 6 of 30 |
| AUC (held-out) | 0.69 | 0.80 |
| Cross-validated accuracy on the other 240 clips | 64.6% | 77.9% |
| Speed per frame | 0.6 ms | 3 ms |

## Limitations

- About 1 in 4 clips is still wrong. Hugging, dancing, sports and crowded scenes can look like fights. Fights that are far away, partly hidden or slow can be missed.
- The threshold was tuned on this one dataset. Check it on footage from your own cameras with `evaluate.py`.
- `cv2.imshow` needs a display, so the live app won't run on a headless server. `evaluate.py` and `score_video` don't need one.

## Project layout

| File | Purpose |
|---|---|
| [main.py](main.py) | Live webcam loop, on-screen label, alert with cooldown |
| [model.py](model.py) | `MotionDetector` (the optical-flow score), `score_video()` and `THRESHOLD` |
| [evaluate.py](evaluate.py) | Accuracy report for a folder of `fight/` and `noFight/` clips |
| [test_model.py](test_model.py) | Tests with synthetic frames, no camera or dataset needed |
| [CHANGELOG.md](CHANGELOG.md) | What changed between versions |

## Contributing

1. Create a branch from `main`.
2. Run the tests, which need no camera:

   ```bash
   python test_model.py
   ```

3. If you change the scoring, run `evaluate.py` on a labelled dataset and include the before and after numbers.
4. Open a pull request describing what you changed and how you tested it.

## License

This repository has no license yet. Until one is added, default copyright applies, so others may view the code but have no legal permission to reuse it.
