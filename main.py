"""Webcam fight detector: flags back-and-forth motion and prints an alert. Run `python main.py`, press q to quit."""
import time
from datetime import datetime

import cv2

from model import THRESHOLD, MotionDetector


def notify_fight_detected(prob):
    """Raise an alert for a likely fight. Swap this print for email/SMS/push when needed."""
    print(f"[ALERT {datetime.now():%Y-%m-%d %H:%M:%S}] Fight likely detected! probability={prob:.2f}")


def main(camera_index=0, prob_threshold=THRESHOLD, cooldown_sec=10.0, window_name="Fight Detector"):
    """Run the live webcam loop until q is pressed, the window is closed, or a frame can't be read."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")
    detector, last_alert = MotionDetector(cap.get(cv2.CAP_PROP_FPS)), None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed; exiting.")
                break
            prob = detector.update(frame)
            if prob is None:
                text, color = "Collecting...", (0, 255, 255)
            else:
                fight = prob >= prob_threshold
                text, color = f"{'fight' if fight else 'normal'} ({prob:.2f})", (0, 0, 255) if fight else (0, 255, 0)
                now = time.monotonic()
                if fight and (last_alert is None or now - last_alert > cooldown_sec):  # cooldown stops alert spam
                    notify_fight_detected(prob)
                    last_alert = now
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
            cv2.imshow(window_name, frame)
            # Stop on q, or when the window was closed (imshow would otherwise reopen it).
            if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
