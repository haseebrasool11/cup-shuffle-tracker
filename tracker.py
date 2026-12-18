"""
Cup Shuffle Tracker - TEENON dabbe AIK JAise rang ke hain.
Pehchan rang se nahi, sirf HARKAT (motion tracking) se hoti hai.

Pipeline (asal computer vision):
1. Show frame: peeli ball detect karke pata chalta hai ball kis dabbe
   ke neeche gayi (jaise insaan dekhta hai). Teen dabbe detect hote hain.
2. Har shuffle frame: image mein dabbon ke rang ke blobs nikalte hain
   (color segmentation + connected components). Aik rang hai, is liye
   jab do dabbe cross karte hain to wo AIK blob mein merge ho jate hain.
3. Har dabbe ka track hai: position + velocity. Har frame pehle
   predicted position = last position + velocity (constant-velocity
   prediction), phir detected blobs ko predicted positions se match
   kiya jata hai (optimal assignment, 6 permutations).
4. Merge ke doran (2 ya 1 blob): tracks coast karte hain - velocity
   se aage barhte rehte hain, aur merged blob ke centroid se halki
   correction milti hai. Split honay par predicted position hi batati
   hai konsa dabba konsa hai - crossing par identity swap nahi hoti.
5. Aakhir mein ball wale track ki jagah (LEFT/MIDDLE/RIGHT) jawab hai.

Tracker ko cup IDs ya ground truth NAHI milta - sirf images milti hain.
NumPy + Pillow only (OpenCV nahi hai is machine par).

Haseeb Rasool - BS Robotics and AI, UOL
"""

import itertools
import time

import numpy as np

from shuffle_sim import (BALL_COLOR, CUP_COLOR, SLOTS, make_shuffle,
                         render_frame)

SCALE = 4                      # tracking image 240x135, tez
MIN_BLOB_AREA = 80             # is se chhota blob noise hai (240x135 par)
MERGE_AREA_RATIO = 1.45        # itna bara blob = do dabbe merge


# ----------------------------------------------------------------------
# Detection: color segmentation + connected components (run-length)
# ----------------------------------------------------------------------
def _color_mask(img, color, tol=60):
    # Channel thresholding (HSV thresholding jaisa kaam): dabbe ka neela
    # rang background/ball/table se alag hai, ball peeli hai.
    arr = np.asarray(img)
    if color == CUP_COLOR:
        return (arr[:, :, 2] > 150) & (arr[:, :, 0] < 110)
    return (arr[:, :, 0] > 200) & (arr[:, :, 1] > 150) & (arr[:, :, 2] < 110)


def _connected_blobs(mask):
    """Run-length connected components. Returns [(cx, cy, area), ...]
    image coordinates mein. Python loop sirf runs par hai (pixels par
    nahi), is liye kamzor machine par bhi tez hai."""
    parent = []
    runs = []          # (row, x0, x1) har run
    prev = []          # pichli row ke run indices

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for row in range(mask.shape[0]):
        line = mask[row]
        if not line.any():
            prev = []
            continue
        d = np.diff(line.astype(np.int8))
        starts = list(np.nonzero(d == 1)[0] + 1)
        ends = list(np.nonzero(d == -1)[0])
        if line[0]:
            starts = [0] + starts
        if line[-1]:
            ends = ends + [len(line) - 1]
        cur = []
        for x0, x1 in zip(starts, ends):
            idx = len(runs)
            runs.append((row, int(x0), int(x1)))
            parent.append(idx)
            cur.append(idx)
            for p in prev:
                _, px0, px1 = runs[p]
                if px0 <= x1 + 1 and x0 <= px1 + 1:
                    union(idx, p)
        prev = cur

    agg = {}
    for i, (row, x0, x1) in enumerate(runs):
        root = find(i)
        length = x1 - x0 + 1
        a = agg.setdefault(root, [0, 0.0, 0.0, 10**9, -1, 10**9, -1])
        a[0] += length
        a[1] += length * (x0 + x1) / 2.0
        a[2] += length * row
        a[3] = min(a[3], x0); a[4] = max(a[4], x1)
        a[5] = min(a[5], row); a[6] = max(a[6], row)
    return [(sx / area, sy / area, area, minx, maxx, miny, maxy)
            for area, sx, sy, minx, maxx, miny, maxy in agg.values()
            if area >= MIN_BLOB_AREA]


def detect_cups(img):
    """Dabbon ke blobs: [(cx, cy, area), ...] full-size coordinates mein."""
    blobs = _connected_blobs(_color_mask(img, CUP_COLOR))
    return [(cx * SCALE, cy * SCALE, area,
             minx * SCALE, maxx * SCALE, miny * SCALE, maxy * SCALE)
            for cx, cy, area, minx, maxx, miny, maxy in blobs]


def detect_ball_x(img):
    """Show frame mein peeli ball ka x-center (full-size), ya None."""
    mask = _color_mask(img, BALL_COLOR)
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    return xs.mean() * SCALE


# ----------------------------------------------------------------------
# Tracking: position + velocity, prediction, assignment, merge coasting
# ----------------------------------------------------------------------
class Track:
    __slots__ = ("pos", "vel")

    def __init__(self, pos):
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(2)


def _assign_3(tracks, blobs):
    """3 tracks <-> 3 blobs, predicted position se optimal matching."""
    pred = [t.pos + t.vel for t in tracks]
    best, best_cost = None, None
    for perm in itertools.permutations(range(3)):
        cost = sum(np.sum((pred[i] - np.array(blobs[perm[i]][:2])) ** 2)
                   for i in range(3))
        if best_cost is None or cost < best_cost:
            best, best_cost = perm, cost
    return best  # track i ko blob best[i]


def _update_single(track, detected):
    """Aik dabba saaf detect hua: position set, velocity smooth update."""
    detected = np.array(detected, dtype=float)
    measured_vel = detected - track.pos
    track.vel = 0.65 * measured_vel + 0.35 * track.vel
    track.pos = detected


CUP_HALF_W = 75        # dabbe ki aadhi chaudai (full-size px)
CUP_TOP = 99           # center se dabbe ke top tak
CUP_BOTTOM = 85        # center se dabbe ke bottom tak


def _update_merged(tracks, idxs, blob):
    """Merge hue dabbe: velocity se coast + merged blob ki maloomat.
    Blob ke kinare (bbox extremes) bahir wale dabbon ke kinare hain:
    leftmost = left dabbe ka left kinara, rightmost = right dabbe ka,
    top = peeche wale ka, bottom = aage wale ka. Is se merge ke doran
    bhi dono centers ka andaza milta rehta hai. Centroid se mean ki
    correction bhi milti hai."""
    pred = {i: tracks[i].pos + tracks[i].vel for i in idxs}
    estimate = {i: pred[i].copy() for i in idxs}
    _cx, _cy, _area, minx, maxx, miny, maxy = blob
    by_x = sorted(idxs, key=lambda i: pred[i][0])
    by_y = sorted(idxs, key=lambda i: pred[i][1])
    if len(idxs) == 2:
        estimate[by_x[0]][0] = minx + CUP_HALF_W
        estimate[by_x[1]][0] = maxx - CUP_HALF_W
        estimate[by_y[0]][1] = miny + CUP_TOP
        estimate[by_y[1]][1] = maxy - CUP_BOTTOM
    else:  # teenon merge: bahir wale kinaron se, darmiyan wala centroid se
        estimate[by_x[0]][0] = minx + CUP_HALF_W
        estimate[by_x[-1]][0] = maxx - CUP_HALF_W
        estimate[by_y[0]][1] = miny + CUP_TOP
        estimate[by_y[-1]][1] = maxy - CUP_BOTTOM
        # teenon ka mean takreeban blob centroid hai, is se darmiyan
        # wale ka andaza nikalta hai: mid = 3*centroid - left - right
        estimate[by_x[1]][0] = 3 * _cx - estimate[by_x[0]][0] - estimate[by_x[-1]][0]
        estimate[by_y[1]][1] = 3 * _cy - estimate[by_y[0]][1] - estimate[by_y[-1]][1]
    for i in idxs:
        new_pos = 0.55 * estimate[i] + 0.45 * pred[i]
        measured_vel = new_pos - tracks[i].pos
        tracks[i].vel = 0.6 * measured_vel + 0.4 * tracks[i].vel
        tracks[i].pos = new_pos


def _step(tracks, blobs):
    """Aik frame ka tracking step, blob count ke hisaab se."""
    if len(blobs) >= 3:
        blobs = sorted(blobs, key=lambda b: -b[2])[:3]
        perm = _assign_3(tracks, blobs)
        for i in range(3):
            _update_single(tracks[i], blobs[perm[i]][:2])
    elif len(blobs) == 2:
        # Aik blob akela dabba, doosra do merge hue dabbe.
        # Bara blob merged hai; konsa track akela hai, ye predicted
        # positions se best combination chun kar tay hota hai.
        pred = [t.pos + t.vel for t in tracks]
        best = None
        for single_track in range(3):
            pair = [i for i in range(3) if i != single_track]
            for single_blob in range(2):
                merged_blob = 1 - single_blob
                cost = (np.sum((pred[single_track]
                                - np.array(blobs[single_blob][:2])) ** 2)
                        + np.sum((np.mean([pred[i] for i in pair], axis=0)
                                  - np.array(blobs[merged_blob][:2])) ** 2))
                if best is None or cost < best[0]:
                    best = (cost, single_track, pair, single_blob, merged_blob)
        _, single_track, pair, single_blob, merged_blob = best
        _update_single(tracks[single_track], blobs[single_blob][:2])
        _update_merged(tracks, pair, blobs[merged_blob])
    elif len(blobs) == 1:
        _update_merged(tracks, [0, 1, 2], blobs[0])
    else:
        for t in tracks:                      # kuch detect nahi: coast
            t.pos = t.pos + t.vel


def track(frames, return_path=False):
    """
    Poori shuffle track karta hai. Sirf images istemal hoti hain.
    Returns: (predicted_slot, seconds) ya return_path=True par
    (predicted_slot, seconds, ball_track_positions_per_processed_frame)
    """
    start = time.perf_counter()

    # Show frame: ball kahan hai + teen dabbe kahan hain
    show = next(f for f in frames if f["phase"] == "show")
    img = render_frame(show, scale=SCALE)
    ball_x = detect_ball_x(img)
    blobs = sorted(detect_cups(img), key=lambda b: b[0])
    if ball_x is None or len(blobs) != 3:
        return (None, time.perf_counter() - start, []) if return_path \
            else (None, time.perf_counter() - start)
    tracks = [Track(b[:2]) for b in blobs]
    ball_track = min(range(3), key=lambda i: abs(tracks[i].pos[0] - ball_x))

    path = [tuple(tracks[ball_track].pos)]
    for frame in frames:
        if frame["phase"] == "show":
            continue
        if frame["phase"] == "stop" and frame is not frames[-1]:
            continue                      # stop ke duplicate frames skip
        img = render_frame(frame, scale=SCALE)
        _step(tracks, detect_cups(img))
        path.append(tuple(tracks[ball_track].pos))

    elapsed = time.perf_counter() - start
    final_x = tracks[ball_track].pos[0]
    slot = min(range(3), key=lambda s: abs(SLOTS[s] - final_x))
    if return_path:
        return slot, elapsed, path
    return slot, elapsed


def run_test(trials=50):
    names = ["LEFT", "MIDDLE", "RIGHT"]
    correct = 0
    total_time = 0.0
    by_speed = {}
    for seed in range(trials):
        swaps = 10 + (seed % 12)          # 10 se 21 swaps
        speed = 1.0 + (seed % 5) * 0.35   # 1.0x se 2.4x speed
        frames, _ball_cup, final_slot = make_shuffle(
            seed=seed, swaps=swaps, speed=speed)
        predicted, elapsed = track(frames)
        total_time += elapsed
        ok = predicted == final_slot
        correct += ok
        bucket = by_speed.setdefault(round(speed, 2), [0, 0])
        bucket[0] += ok
        bucket[1] += 1
        if seed < 5 or not ok:
            print(f"Trial {seed+1:2d}: swaps={swaps:2d} speed={speed:.2f}x "
                  f"asal={names[final_slot]:6s} "
                  f"tracker={names[predicted] if predicted is not None else 'NONE':6s} "
                  f"{'SAHI' if ok else 'GHALAT'}  ({elapsed*1000:.0f} ms)")
    print(f"\nAccuracy: {correct}/{trials} = {correct/trials*100:.1f}%")
    for speed in sorted(by_speed):
        ok, n = by_speed[speed]
        print(f"  speed {speed:.2f}x: {ok}/{n} = {ok/n*100:.0f}%")
    print(f"Average time per shuffle: {total_time/trials*1000:.0f} ms "
          f"({total_time/trials:.2f} second)")


if __name__ == "__main__":
    run_test(50)
