"""
Cup Shuffle Tracker - 8-10 second demo video (MP4, 1280x720)
LinkedIn ke liye. PIL frames + ffmpeg.

Structure (Haseeb ki hidayat, 19 Dec 2026):
  ~1.2s title frame
  ~1.0s ball show (ball dabbe ke samne, phir chhup jati hai)
  ~3.0s ULTRA-FAST shuffle (21 swaps, speed 2.4x, seed 13) - teenon
        dabbe aik rang, KOI ring/label/highlight NAHI, sirf oopar
        "Too fast to follow?" text. Insaan ki aankh ball cup kho degi,
        tracker phir bhi sahi jawab deta hai (asal mein chala kar
        verify kiya gaya hai, jawab fake nahi).
  ~0.5s shuffle rukti hai, chhota pause
  ~1.0s tracker ka jawab: teer (arrow) + "Tracker answer: RIGHT"
  ~1.5s wohi dabba oopar uthta hai, peeli ball neeche se nikalti hai
        + CORRECT + stats (50/50, 0.46s per shuffle)
  ~1.0s end frame (name + GitHub)
Total ~10s, 30 fps.

Tracker asal mein shuffle track karta hai (tracker.py), jawab usi ka
hai - video mein ring sirf dikhaya nahi jata.

Haseeb Rasool - BS Robotics and AI, UOL
"""

import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from shuffle_sim import make_shuffle, render_frame, SLOTS, CUP_Y, CUP_W, CUP_H
from tracker import track

W, H = 1280, 720
SX, SY = W / 960, H / 540          # 960x540 render -> 1280x720 scale
BG = (11, 18, 32)
CUP_COLOR = (37, 99, 235)
YELLOW = (250, 204, 21)
GREEN = (74, 222, 128)
WHITE = (255, 255, 255)
MUTED = (148, 163, 184)
NAMES = ["LEFT", "MIDDLE", "RIGHT"]
FPS = 30

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size, bold=True):
    try:
        return ImageFont.truetype(FONT_PATH if bold else FONT_REG, size)
    except OSError:
        return ImageFont.load_default()


def center_text(d, y, text, f, fill=WHITE):
    bbox = d.textbbox((0, 0), text, font=f)
    x = (W - (bbox[2] - bbox[0])) // 2
    d.text((x, y), text, fill=fill, font=f)


def title_frame():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # teen chhote dabbe decoration, aik hi rang
    for cx in (W // 2 - 220, W // 2, W // 2 + 220):
        d.polygon([(cx - 70, 300), (cx + 70, 300), (cx + 47, 165),
                   (cx - 47, 165)], fill=CUP_COLOR)
        d.ellipse([cx - 47, 152, cx + 47, 178], fill=CUP_COLOR)
    center_text(d, 400, "Cup Shuffle Tracker", font(64))
    center_text(d, 490, "Can AI follow the ball cup by motion alone?",
                font(30, bold=False), MUTED)
    center_text(d, 560, "Haseeb Rasool  |  BS Robotics & AI, UOL",
                font(30), YELLOW)
    return img


def end_frame():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    center_text(d, 250, "Cup Shuffle Tracker", font(56))
    center_text(d, 345, "50/50 correct  |  0.46s per shuffle",
                font(34), GREEN)
    center_text(d, 430, "Haseeb Rasool", font(40), WHITE)
    center_text(d, 495, "BS Robotics & AI, University of Lahore",
                font(28, bold=False), MUTED)
    center_text(d, 560, "GitHub: haseebrasool11", font(30), YELLOW)
    return img


def scaled(frame):
    """960x540 render ko 1280x720 par. Koi ring, koi label nahi."""
    return render_frame(frame, scale=1).resize((W, H), Image.LANCZOS)


def draw_cup(d, cx, cy):
    """1280x720 coordinates mein aik dabba (reveal lift ke liye)."""
    cw, ch = CUP_W * SX, CUP_H * SY
    d.polygon([
        (cx - cw / 2, cy + ch / 2),
        (cx + cw / 2, cy + ch / 2),
        (cx + cw / 3, cy - ch / 2),
        (cx - cw / 3, cy - ch / 2),
    ], fill=CUP_COLOR)
    d.ellipse([cx - cw / 3, cy - ch / 2 - 14 * SY,
               cx + cw / 3, cy - ch / 2 + 14 * SY], fill=CUP_COLOR)


def draw_arrow(d, cx, top_y):
    """Dabbe ki taraf ishara karta peela teer (neeche ki taraf)."""
    d.polygon([(cx - 34, top_y), (cx + 34, top_y), (cx, top_y + 62)],
              fill=YELLOW)
    d.rectangle([cx - 13, top_y - 52, cx + 13, top_y], fill=YELLOW)


def answer_banner(d, text, color):
    d.rectangle([0, H - 108, W, H], fill=BG)
    center_text(d, H - 92, text, font(46), color)


def build(out="cup-shuffle-demo.mp4", seed=13, swaps=21, speed=2.4):
    frames, _ball, final_slot = make_shuffle(seed=seed, swaps=swaps,
                                             speed=speed)
    predicted, elapsed = track(frames)
    ok = predicted == final_slot
    print(f"seed={seed} swaps={swaps} speed={speed}x "
          f"predicted={NAMES[predicted]} asal={NAMES[final_slot]} "
          f"tracking={elapsed*1000:.0f}ms")
    if not ok:
        raise RuntimeError(
            "Tracker is shuffle par ghalat hai - video nahi banegi, "
            "koi aur seed chunein. Jawab fake nahi kiya jata.")

    show = next(f for f in frames if f["phase"] == "show")
    shuffle = [f for f in frames if f["phase"] == "shuffle"]
    stopped = frames[-1]

    # Jawab wala dabba jahan khara hai (predicted slot ka center)
    cup_cx = SLOTS[predicted] * SX
    cup_cy = CUP_Y * SY

    seq = []
    seq += [title_frame()] * 36                       # 1.2s title

    # Ball show ~1.0s: ball dabbe ke samne nazar aati hai
    show_img = scaled(show)
    d = ImageDraw.Draw(show_img)
    center_text(d, 36, "The ball is here - now watch the shuffle",
                font(34), WHITE)
    seq += [show_img] * 30

    # Shuffle ~3.0s ULTRA-FAST: 21 swaps 90 frames mein (7 swaps/sec)
    # KOI ring/label/highlight nahi, sirf oopar sawal wala text
    target = 90
    for i in range(target):
        idx = min(len(shuffle) - 1, int(i * len(shuffle) / target))
        img = scaled(shuffle[idx])
        d = ImageDraw.Draw(img)
        center_text(d, 30, "Too fast to follow?", font(42), YELLOW)
        seq.append(img)

    # Pause ~0.5s: dabbe rukay hue, abhi jawab nahi
    stopped_img = scaled(stopped)
    seq += [stopped_img] * 15

    # Jawab ~1.0s: teer + text, dabba abhi band hai
    ans_img = stopped_img.copy()
    d = ImageDraw.Draw(ans_img)
    draw_arrow(d, cup_cx, cup_cy - CUP_H * SY / 2 - 95)
    answer_banner(d, f"Tracker answer: {NAMES[predicted]}", YELLOW)
    seq += [ans_img] * 30

    # Reveal ~1.5s: dabba oopar uthta hai, ball neeche se nikalti hai
    lift_frames = 18
    for i in range(1, lift_frames + 1):
        t = i / lift_frames
        ease = t * t * (3 - 2 * t)
        img = stopped_img.copy()
        d = ImageDraw.Draw(img)
        # purani jagah saaf karein (background + table line dobara)
        cw = CUP_W * SX
        d.rectangle([cup_cx - cw / 2 - 4, cup_cy - CUP_H * SY / 2 - 22,
                     cup_cx + cw / 2 + 4, cup_cy + CUP_H * SY / 2 + 4],
                    fill=BG)
        d.line([(60 * SX, 440 * SY), ((960 - 60) * SX, 440 * SY)],
               fill=(51, 65, 85), width=5)
        # ball table par, dabbe ke neeche se zahir
        # (banner H-150 se shuru hota hai, ball us se oopar rakhein)
        r = 24 * SX
        ball_cy = 440 * SY - r             # table line par baithi ball
        if ease > 0.25:
            d.ellipse([cup_cx - r, ball_cy - r, cup_cx + r, ball_cy + r],
                      fill=YELLOW)
        # dabba oopar utha hua
        draw_cup(d, cup_cx, cup_cy - ease * 185)
        draw_arrow(d, cup_cx, cup_cy - CUP_H * SY / 2 - 95 - ease * 185)
        answer_banner(d, f"Tracker answer: {NAMES[predicted]}", YELLOW)
        seq.append(img)

    # Reveal hold: CORRECT + stats
    reveal_img = seq[-1].copy()
    d = ImageDraw.Draw(reveal_img)
    d.rectangle([0, H - 130, W, H], fill=BG)
    center_text(d, H - 122,
                f"{NAMES[predicted]} - " + ("CORRECT" if ok else "WRONG"),
                font(48), GREEN if ok else (248, 113, 113))
    center_text(d, H - 52,
                "50/50 correct in testing  |  0.46s per shuffle",
                font(30, bold=False), MUTED)
    seq += [reveal_img] * 27

    seq += [end_frame()] * 30                         # 1.0s end
    print(f"total frames={len(seq)} duration={len(seq)/FPS:.2f}s")

    tmp = tempfile.mkdtemp(prefix="cupvideo_")
    try:
        for i, img in enumerate(seq):
            img.save(os.path.join(tmp, f"f{i:04d}.png"))
        cmd = ["ffmpeg", "-y", "-framerate", str(FPS),
               "-i", os.path.join(tmp, "f%04d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "20", "-movflags", "+faststart", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Poster: reveal frame (ball zahir, dabba utha hua)
    reveal_img.save("poster.png")
    print(f"{out} tayyar, poster.png (reveal frame) save ho gaya")
    return predicted, final_slot


if __name__ == "__main__":
    build()
