import cv2
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import json
from tqdm import tqdm
from scipy.ndimage import uniform_filter1d

def get_video_duration(filepath):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', filepath],
        capture_output=True, text=True
    )
    info = json.loads(result.stdout)
    return float(info['format']['duration'])

filepath = '/media/ben3X/(F)Tone_Shock/Raw/F046/F046_Day1.MOV'
duration = get_video_duration(filepath)

ROI_Y1, ROI_Y2 = 1000, 1800
ROI_X1, ROI_X2 = 0000, 1100
PLOT_EVERY = 30
DISPLAY_SCALE = 0.5
DIFF_THRESHOLD = 15  # pixels below this are treated as background noise
MIN_SCORE = 500
SMOOTH_WINDOW = 10

video = cv2.VideoCapture(filepath)
backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=10)

success, prev_frame = video.read()
roi = prev_frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
prev_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

# After video.read() for prev_frame, warm up MOG2
WARMUP_FRAMES = 100
for _ in range(WARMUP_FRAMES):
    success, frame = video.read()
    if not success:
        break
    roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    backSub.apply(gray)

# --- live plot setup (this was missing) ---
plt.ion()
fig, ax = plt.subplots()
line, = ax.plot([], [], color='red', linewidth=2, label='smoothed')
vline = ax.axvline(0, color='k', linestyle='--')
ax.set_xlim(0, duration)
ax.set_ylabel("Motion score (foreground pixels)")
ax.set_xlabel("Time (s)")
ax.set_title("Mouse movement over time")
ax.legend()

motion_trace = []
frame_idx = 0
pbar = tqdm()

while True:
    success, frame = video.read()
    if not success:
        break

    roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    # MOG2 background subtraction
    fg_mask = backSub.apply(gray)
    score = fg_mask.sum() / 255  # count of foreground pixels

    # Also show diff for debugging
    diff = cv2.absdiff(gray, prev_gray)
    _, thresh = cv2.threshold(diff, DIFF_THRESHOLD, 1, cv2.THRESH_BINARY)
    diff_display = cv2.resize(diff, (0, 0), fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    diff_amplified = cv2.applyColorMap(diff_display * 10, cv2.COLORMAP_HOT)
    cv2.imshow('Diff', diff_amplified)

    motion_trace.append(0 if score < MIN_SCORE else score)
    prev_gray = gray
    frame_idx += 1

    # Video display with ROI box
    display = cv2.resize(frame, (0, 0), fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    cv2.rectangle(display,
                  (int(ROI_X1 * DISPLAY_SCALE), int(ROI_Y1 * DISPLAY_SCALE)),
                  (int(ROI_X2 * DISPLAY_SCALE), int(ROI_Y2 * DISPLAY_SCALE)),
                  (0, 255, 0), 2)
    cv2.imshow('Video', display)

    if frame_idx % PLOT_EVERY == 0 and len(motion_trace) > SMOOTH_WINDOW:
        t = np.linspace(0, duration * (frame_idx / len(motion_trace)), len(motion_trace))
        smoothed = uniform_filter1d(motion_trace, size=SMOOTH_WINDOW)
        line.set_data(t, smoothed)
        vline.set_xdata([t[-1]])
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.001)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    pbar.update(1)

pbar.close()
cv2.destroyAllWindows()

# --- final plot ---
motion_smoothed = uniform_filter1d(motion_trace, size=SMOOTH_WINDOW)
time = np.linspace(0, duration, len(motion_trace))

ax.clear()
ax.plot(time, motion_trace, alpha=0.3, color='blue', label='raw')
ax.plot(time, motion_smoothed, color='red', linewidth=2, label='smoothed')
ax.set_ylabel("Motion score (foreground pixels)")
ax.set_xlabel("Time (s)")
ax.set_title("Mouse movement over time")
ax.legend()

plt.ioff()
plt.show()