"""
Demo GIF banata hai: teenon dabbe AIK rang ke, ball shuru mein dikhti
hai, phir tracker ka peela ring ball wale dabbe ko HARKAT se follow
karta hai (rang se pehchan mumkin nahi), aakhir mein jawab likha aata hai.
"""

from PIL import ImageDraw, ImageFont

from shuffle_sim import make_shuffle, render_frame
from tracker import track

NAMES = ["LEFT", "MIDDLE", "RIGHT"]


def make_demo(seed=7, swaps=12, speed=1.7, out="demo.gif"):
    frames, _ball_cup, final_slot = make_shuffle(seed=seed, swaps=swaps,
                                                 speed=speed)
    predicted, elapsed, path = track(frames, return_path=True)

    processed = [next(f for f in frames if f["phase"] == "show")]
    processed += [f for f in frames if f["phase"] == "shuffle"]
    processed.append(frames[-1])
    assert len(processed) == len(path), (len(processed), len(path))

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        small = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = small = ImageFont.load_default()

    images = []
    for i, (frame, (tx, ty)) in enumerate(zip(processed, path)):
        if i % 2 == 1 and frame["phase"] == "shuffle":
            continue                      # GIF chhota rakhne ke liye
        img = render_frame(frame, scale=2).convert("RGB")   # 480x270
        d = ImageDraw.Draw(img)
        x, y = tx / 2, ty / 2
        d.ellipse([x - 52, y - 62, x + 52, y + 62],
                  outline=(250, 204, 21), width=4)
        d.text((x - 42, y - 88), "BALL CUP", fill=(250, 204, 21), font=small)
        if frame["phase"] == "show":
            d.text((12, 10), "Ball yahan hai - ab shuffle dekhein",
                   fill=(255, 255, 255), font=small)
        images.append(img)

    # Aakhri frame par jawab, kuch dair ruka hua
    last = images[-1].copy()
    d = ImageDraw.Draw(last)
    ok = predicted == final_slot
    text = f"Tracker jawab: {NAMES[predicted]}  ({'SAHI' if ok else 'GHALAT'})"
    d.rectangle([0, 232, 480, 270], fill=(11, 18, 32))
    d.text((12, 240), text, fill=(74, 222, 128) if ok else (248, 113, 113),
           font=font)
    images += [last] * 18

    images[0].save(out, save_all=True, append_images=images[1:],
                   duration=70, loop=0, optimize=True)
    print(f"{out}: predicted={NAMES[predicted]} asal={NAMES[final_slot]} "
          f"tracking time={elapsed*1000:.0f} ms, frames={len(images)}")


if __name__ == "__main__":
    make_demo()
