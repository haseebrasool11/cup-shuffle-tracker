"""
Cup Shuffle Simulator - apni animation banata hai taake tracker test ho sake.
Teen dabbe (cups), TEENON KA RANG AUR SHAKAL BILKUL AIK JAISI hai.
Aik dabbe ke neeche ball chhupi hai.

- Show phase: ball nazar aati hai (dabbe ke samne), taake dekhne wala
  jaan sake ball kis dabbe ke neeche gayi - bilkul asal game ki tarah.
- Shuffle phase: ball chhupi hui, dabbe aik jaise, pehchan sirf
  HARKAT (motion) se ho sakti hai.
- Ground truth (asal positions / final slot) sirf accuracy naapne ke
  liye record hota hai. Tracker ko sirf rendered images milti hain,
  cup IDs ya ground truth NAHI milta.

Haseeb Rasool - BS Robotics and AI, UOL
"""

import math
import random

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 960, 540
CUP_W, CUP_H = 150, 170
SLOTS = [180, 480, 780]          # teen jagah ke x-center
CUP_Y = 330                      # dabbon ki y position (center)

CUP_COLOR = (37, 99, 235)        # TEENON dabbon ka AIK hi rang (blue)
BG = (11, 18, 32)
BALL_COLOR = (250, 204, 21)      # ball peeli, sirf show phase mein dikhti hai


class Cup:
    def __init__(self, cup_id, slot):
        self.cup_id = cup_id     # sirf ground truth ke liye, tracker ko nahi milta
        self.slot = slot
        self.x = SLOTS[slot]
        self.y = CUP_Y
        self.has_ball = False


def make_shuffle(seed=42, swaps=14, speed=1.0):
    """
    Shuffle plan banata hai.
    Returns: (frames, ball_cup_id, final_slot_of_ball)
    frames ground truth hain - in se images render hoti hain aur
    aakhir mein accuracy naapi jati hai. Tracker inhein nahi dekhta.
    """
    rng = random.Random(seed)
    cups = [Cup(i, i) for i in range(3)]
    ball_cup = rng.randrange(3)
    cups[ball_cup].has_ball = True

    frames = []

    def snapshot(phase):
        frames.append({
            "phase": phase,
            "cups": [(c.cup_id, round(c.x), round(c.y)) for c in cups],
            "ball_cup": ball_cup,
        })

    # Phase 1: ball dikhao
    for _ in range(18):
        snapshot("show")

    # Phase 2: shuffle - swaps
    for _ in range(swaps):
        a, b = rng.sample(range(3), 2)
        cup_a = next(c for c in cups if c.slot == a)
        cup_b = next(c for c in cups if c.slot == b)
        steps = max(6, int(22 / speed))
        start_a, start_b = cup_a.x, cup_b.x
        for s in range(1, steps + 1):
            t = s / steps
            ease = t * t * (3 - 2 * t)          # smoothstep
            cup_a.x = start_a + (SLOTS[b] - start_a) * ease
            cup_b.x = start_b + (SLOTS[a] - start_b) * ease
            # aik dabba aage se, doosra peeche se - arc motion
            cup_a.y = CUP_Y + math.sin(t * math.pi) * 55
            cup_b.y = CUP_Y - math.sin(t * math.pi) * 55
            snapshot("shuffle")
        cup_a.slot, cup_b.slot = b, a
        cup_a.x, cup_b.x = SLOTS[b], SLOTS[a]
        cup_a.y = cup_b.y = CUP_Y

    # Phase 3: ruk jao
    for _ in range(15):
        snapshot("stop")

    final_slot = cups[ball_cup].slot
    return frames, ball_cup, final_slot


def render_frame(frame, scale=1):
    """
    Frame ko image banata hai. TEENON dabbe aik hi rang/shakal ke.
    Ball sirf show phase mein nazar aati hai, shuffle mein chhupi.
    scale=1 full size (demo), scale=3 chhota (tracking, tez).
    Yehi image tracker ko milti hai - is ke ilawa kuch nahi.
    """
    w, h = WIDTH // scale, HEIGHT // scale
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.line([(60 // scale, 440 // scale), ((WIDTH - 60) // scale, 440 // scale)],
           fill=(51, 65, 85), width=max(1, 4 // scale))
    cw, ch = CUP_W // scale, CUP_H // scale
    # peeche wala dabba pehle, aage wala baad mein (y se sort) - occlusion
    for _cup_id, x, y in sorted(frame["cups"], key=lambda c: c[2]):
        x, y = x // scale, y // scale
        d.polygon([
            (x - cw // 2, y + ch // 2),
            (x + cw // 2, y + ch // 2),
            (x + cw // 3, y - ch // 2),
            (x - cw // 3, y - ch // 2),
        ], fill=CUP_COLOR)
        d.ellipse([x - cw // 3, y - ch // 2 - 14 // scale,
                   x + cw // 3, y - ch // 2 + 14 // scale], fill=CUP_COLOR)
    if frame["phase"] == "show":
        # ball dabbe ke samne, table par - dekhne wale ko pata chale
        # ball kis dabbe ke neeche ja rahi hai
        bx = SLOTS[frame["ball_cup"]] // scale
        r = max(3, 24 // scale)
        cy = 462 // scale
        d.ellipse([bx - r, cy - r, bx + r, cy + r], fill=BALL_COLOR)
    return img


if __name__ == "__main__":
    frames, ball_cup, final_slot = make_shuffle()
    print(f"Total frames: {len(frames)}")
    print(f"Ball aakhir mein jagah (slot): {final_slot}  (0=left, 1=middle, 2=right)")
