# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project has no version tags yet, so past entries are dated.

## [Unreleased]

### Added
- `evaluate.py`: accuracy, precision, recall and confusion matrix for a folder of `fight/` and `noFight/` clips. Files that can't be opened as video are skipped and counted.
- `score_video(path)`: one score per clip, and an `IOError` for a file that can't be opened instead of silently scoring nothing.
- Validation of `MotionDetector` settings (raises `ValueError`).
- Tests that check steady vs back-and-forth motion, window expiry, bad settings, frame-rate fallback and `score_video`.
- A full README and a `.gitignore`.

### Changed
- New scoring method in `MotionDetector`: optical flow, comparing how far each pixel travels with how far it actually gets over 0.5 s. Steady motion (walking, traffic) now scores low, and camera pan and shake are cancelled. On 60 held-out Kaggle surveillance clips, accuracy went from 51.7% to 73.3% and AUC from 0.69 to 0.80. Cost per frame is about 3 ms.
- `MotionDetector(fps, width, window_sec, percentile)` replaces `ActionRecognizer`. Frames are shrunk to 160 px first, so resolution and frame rate no longer change the score.
- The default threshold is now `model.THRESHOLD = 0.062`, chosen by cross-validation, instead of 0.6. The old 0.6 caught 1 of 30 held-out fights.
- Startup time went from 6.7 s to 0.5 s, because PyTorch is no longer imported.
- `prob_threshold` now sets both the on-screen label and the alert. Before, the label used a hard-coded 0.6.
- The alert cooldown uses `time.monotonic()`, so changing the system clock no longer affects it.

### Fixed
- Closing the preview window now quits the app. Before, the window reopened and the camera kept running.
- A frame rate outside 0-120 fps (some containers report 1000 or 90000) now falls back to 30 instead of inflating every score.

### Removed
- The PyTorch path (torchvision `r3d_18` video model). It crashed on its first prediction with a `RuntimeError` (the clip reached the model's preprocessing in the wrong tensor shape), and its output never fed into the fight score anyway.
- `torch` and `torchvision` from `requirements.txt`: about 1.2 GiB less to install, and no 127 MiB weights download.
- `utils.py`. `notify_fight_detected()` now lives in `main.py`.

## 2026-07-23
### Added
- Project title in the README.

## 2025-08-22
### Added
- First version: webcam loop, motion-based fight score, optional PyTorch `r3d_18` path, and a printed alert with a 10-second cooldown.
