import os
import tempfile

import cv2
import numpy as np

from model import THRESHOLD, MotionDetector, score_video

rng = np.random.default_rng(0)
TEXTURE = cv2.resize(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST)


def frame_with_patch(dx):
    """Static background with a textured 80x80 patch shifted dx pixels to the right."""
    f = np.full((240, 320, 3), 90, np.uint8)
    f[80:160, 120 + dx:200 + dx] = TEXTURE[80:160, 120:200]
    return f


def run(frames, fps=30.0):
    d = MotionDetector(fps)
    return [d.update(f) for f in frames]


def test_warmup_and_still_scene():
    out = run([frame_with_patch(0)] * 20)
    assert out[:15] == [None] * 15 and out[15] is not None  # 0.5 s at 30 fps = 15 flows = 16 frames
    assert out[-1] < 0.01


def test_back_and_forth_beats_steady_motion():
    shaking = run([frame_with_patch(8 if i % 2 else -8) for i in range(30)])[-1]
    sliding = run([frame_with_patch(-28 + 2 * i) for i in range(30)])[-1]  # same object moving steadily one way
    assert shaking > THRESHOLD > sliding, (shaking, sliding)


def test_motion_leaves_the_window():
    out = run([frame_with_patch(8 if i % 2 else -8) for i in range(20)] + [frame_with_patch(0)] * 20)
    assert out[19] > THRESHOLD and out[-1] < 0.01


def test_bad_settings_and_bad_path():
    assert MotionDetector(1000).fps == MotionDetector(0).fps == 30.0  # bogus container fps falls back
    for kw in ({"width": 4}, {"window_sec": 0}, {"percentile": 0}):
        try:
            MotionDetector(**kw)
            raise AssertionError(f"{kw} accepted")
        except ValueError:
            pass
    try:
        score_video("no_such_clip.mp4")
        raise AssertionError("missing file accepted")
    except IOError:
        pass


def test_score_video():
    path = os.path.join(tempfile.mkdtemp(), "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(30):
        w.write(frame_with_patch(8 if i % 2 else -8))
    w.release()
    assert score_video(path) > THRESHOLD


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
