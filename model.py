"""Fight score from optical flow: how fast things move back and forth without going anywhere.

Per pixel, over the last `window_sec`: path = sum of flow speeds, net = length of the summed flow.
path - net is motion that cancels out (punches, shoving, grappling). Walking, running and traffic
move steadily one way, so path ~= net and they score low even when fast or close to the camera.
"""
from collections import deque

import cv2
import numpy as np

THRESHOLD = 0.062  # chosen by 5-fold cross-validation on 240 Kaggle surveillance clips; see README


class MotionDetector:
    """Streaming fight scorer: feed frames one at a time with update()."""

    def __init__(self, fps=30.0, width=160, window_sec=0.5, percentile=99):
        """fps: source frame rate (0 or implausible values fall back to 30). width: analysis width in pixels.
        window_sec: sliding window length. percentile: which percentile of the per-pixel score to report."""
        if width < 16 or window_sec <= 0 or not 0 < percentile <= 100:
            raise ValueError("need width >= 16, window_sec > 0 and 0 < percentile <= 100")
        self.fps = fps if fps and 0 < fps <= 120 else 30.0  # webcams can report 0; some containers report a timebase
        self.k = int(min(15, max(2, round(window_sec * self.fps))))  # flows per window; warm-up ends by frame 16
        self.width, self.percentile = width, percentile
        self.prev, self.flows = None, deque()

    def update(self, frame):
        """Add one BGR frame. Returns a fight score in [0, 1), or None while the first window fills."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.width, max(8, round(h * self.width / w))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, gray
        if prev is None:
            return None
        flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0).reshape(-1, 2)
        flow -= np.median(flow[::7], axis=0)  # remove camera pan/shake
        mag = np.sqrt((flow * flow).sum(axis=1))
        if not self.flows:
            self.net, self.path = np.zeros(flow.shape), np.zeros(mag.shape)
        self.flows.append((flow, mag))
        self.net += flow
        self.path += mag
        if len(self.flows) > self.k:
            f0, m0 = self.flows.popleft()
            self.net -= f0
            self.path -= m0
        if len(self.flows) < self.k:
            return None
        jitter = (self.path - np.sqrt((self.net * self.net).sum(axis=1))) * (self.fps / (self.k * self.width))
        j = max(0.0, float(np.percentile(jitter, self.percentile)))  # frame-widths per second
        return j / (1.0 + j)


def score_video(path):
    """Highest window score in a video file, or None if it is too short to score. Raises if it can't be opened."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {path}")
    detector, best = MotionDetector(cap.get(cv2.CAP_PROP_FPS)), None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return best
            s = detector.update(frame)
            if s is not None and (best is None or s > best):
                best = s
    finally:
        cap.release()
