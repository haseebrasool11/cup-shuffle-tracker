"""
Cup Shuffle Tracker - REAL CAMERA / VIDEO version
==================================================

Ye file asal camera ya apni record ki hui video par chalti hai.
Teen dabbe aik hi rang ke rakhein, ball aik ke neeche chhupayein,
shuffle karein - tracker ball wale dabbe ko follow karega.

Chalana (Windows laptop par):
    py camera_tracker.py                  <- live webcam
    py camera_tracker.py --video test.mp4 <- video file

Controls:
    1 / 2 / 3   : ball wala dabba chunein (LEFT / MIDDLE / RIGHT)
                  ya mouse se ball wale dabbe par click karein
    SPACE       : shuffle ruk jaye to dabayein - jawab aayega
    R           : reset (naya round)
    Q           : band karein (quit)

Zaroorat: OpenCV. Install karne ke liye:
    py -m pip install opencv-contrib-python

Haseeb Rasool - BS Robotics and Artificial Intelligence, UOL
"""

import argparse
import sys

try:
    import cv2
except ImportError:
    print("ERROR: OpenCV install nahi hai.")
    print("Pehle ye command chalain, phir dobara try karein:")
    print("    py -m pip install opencv-contrib-python")
    sys.exit(1)

import numpy as np


# ----------------------------------------------------------------------
# Tracker banana: CSRT sab se acha hai, phir KCF.
# Dono opencv-contrib mein hote hain. Agar na milein to hum apna
# color-blob + motion wala tareeqa istemal karenge (neeche BlobTracker).
# ----------------------------------------------------------------------
def make_opencv_tracker():
    """(tracker, naam) wapas deta hai, ya (None, None) agar na mile."""
    # Naye OpenCV mein TrackerCSRT_create, purane mein legacy module
    for name in ("TrackerCSRT", "TrackerKCF"):
        create = getattr(cv2, name + "_create", None)
        if create is not None:
            return create(), name
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None:
            create = getattr(legacy, name + "_create", None)
            if create is not None:
                return create(), name
    return None, None


class BlobTracker:
    """
    Fallback tracker jab OpenCV contrib na ho.
    Dabbe ka rang click se seekhta hai, phir har frame mein us rang ke
    blobs dhoondh kar velocity prediction se ball wala dabba follow
    karta hai - bilkul tracker.py wale tareeqe ki tarah.
    """

    def __init__(self):
        self.cup_color = None      # BGR rang jo click se seekha
        self.pos = None            # (x, y) ball wale dabbe ka center
        self.vel = (0.0, 0.0)      # speed (pixels per frame)
        self.box = None            # (x, y, w, h)

    def init(self, frame, box):
        x, y, w, h = [int(v) for v in box]
        self.box = (x, y, w, h)
        self.pos = (x + w / 2, y + h / 2)
        self.vel = (0.0, 0.0)
        # Dabbe ke beech wale hisse ka average rang seekho
        cx, cy = int(self.pos[0]), int(self.pos[1])
        patch = frame[max(0, cy - 10):cy + 10, max(0, cx - 10):cx + 10]
        if patch.size:
            self.cup_color = patch.reshape(-1, 3).mean(axis=0)

    def update(self, frame):
        """(ok, box) wapas deta hai."""
        if self.cup_color is None:
            return False, self.box
        # Rang se mask: dabbe ke rang ke qareeb wale pixels
        diff = np.abs(frame.astype(int) - self.cup_color.astype(int))
        mask = (diff[:, :, 0] < 45) & (diff[:, :, 1] < 45) & (diff[:, :, 2] < 45)
        mask_u8 = (mask.astype(np.uint8)) * 255
        # Chhota noise saaf karo
        kernel = np.ones((5, 5), np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        # Predicted position = pichli jagah + speed
        pred = (self.pos[0] + self.vel[0], self.pos[1] + self.vel[1])
        best, best_dist = None, 1e18
        for cnt in contours:
            if cv2.contourArea(cnt) < 800:      # bohat chhota = noise
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            center = (x + w / 2, y + h / 2)
            dist = (center[0] - pred[0]) ** 2 + (center[1] - pred[1]) ** 2
            if dist < best_dist:
                best, best_dist = (x, y, w, h), dist
        if best is None:
            # Dabba nazar nahi aaya (merge/occlusion) - prediction par coast karo
            self.pos = pred
            x = int(self.pos[0] - self.box[2] / 2)
            y = int(self.pos[1] - self.box[3] / 2)
            self.box = (x, y, self.box[2], self.box[3])
            return True, self.box
        x, y, w, h = best
        new_pos = (x + w / 2, y + h / 2)
        # Velocity update (thoda smooth karke)
        self.vel = (0.6 * (new_pos[0] - self.pos[0]) + 0.4 * self.vel[0],
                    0.6 * (new_pos[1] - self.pos[1]) + 0.4 * self.vel[1])
        self.pos = new_pos
        self.box = best
        return True, self.box


# ----------------------------------------------------------------------
# Madadgaar functions
# ----------------------------------------------------------------------
def slot_name(x_center, frame_width):
    """Screen ko teen hisso mein baant kar LEFT/MIDDLE/RIGHT."""
    if x_center < frame_width / 3:
        return "LEFT"
    if x_center < 2 * frame_width / 3:
        return "MIDDLE"
    return "RIGHT"


def box_for_slot(slot, frame_w, frame_h):
    """1/2/3 dabane par us hisse ke beech mein default box."""
    w, h = frame_w // 6, frame_h // 3
    cx = frame_w * (slot + 0.5) / 3
    cy = frame_h * 0.6
    return (int(cx - w / 2), int(cy - h / 2), int(w), int(h))


def draw_label(frame, text, org, color=(0, 255, 255), scale=0.8):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 2, cv2.LINE_AA)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Cup Shuffle Tracker - real camera / video")
    parser.add_argument("--video", default=None,
                        help="Video file ka path (na dein to live webcam chalega)")
    args = parser.parse_args()

    # --- Video source kholo ---
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"ERROR: Video file nahi khuli: {args.video}")
            print("Check karein: file ka naam aur path sahi hai?")
            print("Misal: py camera_tracker.py --video test.mp4")
            sys.exit(1)
        print(f"Video file chal rahi hai: {args.video}")
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Camera nahi mila.")
            print("Check karein: camera laga hai? Kisi aur app mein to nahi khula?")
            print("Windows Settings > Privacy > Camera mein ijazat on karein.")
            sys.exit(1)
        print("Live webcam chal raha hai.")

    tracker, tracker_name = make_opencv_tracker()
    if tracker is not None:
        print(f"OpenCV tracker istemal hoga: {tracker_name}")
    else:
        print("NOTE: OpenCV contrib tracker (CSRT/KCF) nahi mila.")
        print("Apna color-blob tracker istemal hoga - ye bhi chalta hai,")
        print("lekin behtar result ke liye install karein:")
        print("    py -m pip install opencv-contrib-python")
        tracker = BlobTracker()
        tracker_name = "BlobTracker (fallback)"

    state = "choose"          # choose -> tracking -> answer
    box = None
    answer = ""
    click_point = [None]      # mouse click ki jagah

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_point[0] = (x, y)

    cv2.namedWindow("Cup Shuffle Tracker")
    cv2.setMouseCallback("Cup Shuffle Tracker", on_mouse)

    print("\nStep 1: Ball wale dabbe par CLICK karein, ya 1/2/3 dabayein.")
    print("Step 2: Shuffle karein - tracker peela ring laga kar follow karega.")
    print("Step 3: Shuffle ruk jaye to SPACE dabayein - jawab aayega.")
    print("R = reset, Q = band\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            if args.video:
                print("Video khatam ho gayi. R dabayein ya Q se band karein.")
                # Aakhri frame par ruke raho taake jawab dikh sake
                key = cv2.waitKey(0) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    break
                if key in (ord('r'), ord('R')):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    state, box, answer = "choose", None, ""
                    continue
                break
            print("ERROR: Camera se frame nahi mila. Band kar raha hoon.")
            break

        frame_h, frame_w = frame.shape[:2]
        display = frame.copy()

        # --- Mouse click se dabba chuna gaya? ---
        if state == "choose" and click_point[0] is not None:
            cx, cy = click_point[0]
            w, h = frame_w // 6, frame_h // 3
            box = (int(cx - w / 2), int(cy - h / 2), int(w), int(h))
            tracker, _ = make_opencv_tracker()
            if tracker is None:
                tracker = BlobTracker()
            tracker.init(frame, box)
            state = "tracking"
            click_point[0] = None
            print("Ball wala dabba chun liya. Ab shuffle karein!")

        # --- Tracking ---
        if state in ("tracking", "answer") and box is not None:
            if state == "tracking":
                ok, new_box = tracker.update(frame)
                if ok:
                    box = tuple(int(v) for v in new_box)
                else:
                    draw_label(display, "Tracker kho gaya! R dabayein",
                               (20, 40), (0, 0, 255))
            x, y, w, h = [int(v) for v in box]
            center = (x + w // 2, y + h // 2)
            # Peela ring + box + label
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
            cv2.circle(display, center, max(w, h) // 2 + 15,
                       (0, 255, 255), 3)
            draw_label(display, "BALL CUP", (x, max(25, y - 12)))

        # --- Screen par hidayat ---
        if state == "choose":
            draw_label(display, "Ball wale dabbe par CLICK karein ya 1/2/3 dabayein",
                       (20, 40))
        elif state == "tracking":
            draw_label(display, "Shuffle karein... ruk jaye to SPACE dabayein",
                       (20, 40))
        elif state == "answer":
            draw_label(display, f"JAWAB: Ball {answer} wale dabbe mein hai",
                       (20, 40), (0, 255, 0), 1.0)
            draw_label(display, "Naya round: R    Band: Q", (20, 80))

        cv2.imshow("Cup Shuffle Tracker", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):        # Q ya Esc = band
            break
        elif key in (ord('r'), ord('R')):          # R = reset
            state, box, answer = "choose", None, ""
            if args.video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            print("Reset ho gaya. Ball wala dabba phir chunein.")
        elif state == "choose" and key in (ord('1'), ord('2'), ord('3')):
            slot = key - ord('1')                  # 0, 1, 2
            box = box_for_slot(slot, frame_w, frame_h)
            tracker, _ = make_opencv_tracker()
            if tracker is None:
                tracker = BlobTracker()
            tracker.init(frame, box)
            state = "tracking"
            print(f"Ball wala dabba: {slot_name(box[0] + box[2] / 2, frame_w)}")
            print("Ab shuffle karein!")
        elif state == "tracking" and key == 32:    # SPACE = jawab
            x, y, w, h = box
            answer = slot_name(x + w / 2, frame_w)
            state = "answer"
            print(f"\nJAWAB: Ball {answer} wale dabbe mein hai.")
            print("Dabba utha kar check karein! Naya round: R, band: Q\n")

    cap.release()
    cv2.destroyAllWindows()
    print("Band ho gaya. Allah Hafiz!")


if __name__ == "__main__":
    main()
