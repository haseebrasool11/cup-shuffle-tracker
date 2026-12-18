# Cup Shuffle Tracker

Hi, I am Haseeb Rasool, BS Robotics and AI student at University of Lahore.
This is a small computer vision project I made to learn object tracking.

There are three cups. All three cups have the same color and same shape.
A ball is hidden under one cup, then cups are shuffled very fast.
My tracker follows the ball cup only by its motion and in the end
tells the answer: LEFT, MIDDLE or RIGHT.

![Demo](demo.gif)

## Why I made this

In my object detection project I was only detecting objects in one image.
I wanted to learn tracking, which means following the same object in
every frame of a video. This shuffle problem looked simple but it is
not, because all cups look same. When two cups cross each other, they
become one blob in the image. After they separate, tracker must know
which cup is which. This is the main problem in this project.

## How it works

1. First the ball is shown in front of its cup, so tracker knows
   under which cup the ball went. Same like a human watching.
2. In every frame, cups are detected by color segmentation and
   connected components. I used only NumPy and Pillow for this part.
3. Every cup has a track with position and velocity. In each frame
   I predict next position = last position + velocity, then match
   detected cups with predicted positions.
4. When cups merge into one blob, tracks keep moving with their
   velocity and take small correction from the merged blob. When
   cups separate again, predicted position tells which cup is which,
   so identity does not swap in crossing.
5. In the end, position of ball cup track is the answer.

Tracker only gets images. It does not get cup IDs or real answer.
Real answer is only used for checking accuracy in testing.

## How to run

```
pip install numpy pillow
py tracker.py
```

This runs 50 test shuffles and prints accuracy and time.

For demo gif:

```
py make_demo.py
```

## Real camera version

I also made a version for webcam and video file using OpenCV.

```
py -m pip install opencv-contrib-python
py camera_tracker.py
py camera_tracker.py --video test.mp4
```

Click on ball cup or press 1, 2, 3. Then shuffle the cups.
Press SPACE when shuffle stops, it will show the answer.
R for new round, Q for quit.

## My test results

50 shuffles, 10 to 21 swaps, speed 1.0x to 2.4x:

- Accuracy: 50/50 correct
- Time: about 0.46 second per shuffle
- I also tested 40 new shuffles, all 40 correct
- At 3.0x speed accuracy drops to 11/20. At that speed cups move
  too much between frames and tracker loses identity in merging.
  I am keeping this result also, because this is the real limit.

## What I learned

- Detection and tracking are different things. Finding cups is easy,
  following same looking cups is hard.
- Velocity prediction is very important. Only nearest position
  matching fails when cups cross.
- Merged blobs are a real problem in tracking, not only in this project.

## Limitations

- This is my own animation, background is clean. Real camera has
  light, blur and hand occlusion problems, so accuracy will be less.
- Very fast shuffle (3.0x) breaks the tracker, result is written above.
- This project is only for learning. Online games use RNG, result
  is decided before animation, so tracking cannot beat them.

## Files

- `shuffle_sim.py` - shuffle animation, all cups same color
- `tracker.py` - detection + motion tracking + test
- `camera_tracker.py` - webcam / video version with OpenCV
- `make_demo.py` - makes demo.gif
- `make_video.py` - makes demo video
- `demo.gif` - demo of tracker
