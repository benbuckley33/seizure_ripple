import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import subprocess
import json

def get_video_duration(filepath):
    result = subprocess.run(
        [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'json',
            filepath
        ],
        capture_output=True, text=True
    )
    info = json.loads(result.stdout)
    return float(info['format']['duration'])

filepath = '/media/ben3X/(C)LFP_Ripples/Raw/Record1.wmv'
duration = get_video_duration(filepath)
print(f'Duration: {duration:.2f}s')

video = cv2.VideoCapture(filepath)
success, prev_frame = video.read()
roi = prev_frame[200:400, 268:510]
prev_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)
motion_trace = []
pbar = tqdm()

#main loop
while True:
    success, frame = video.read()
    if not success:
        print(f'Failed at frame: {len(motion_trace)}')
        break
    roi = frame[200:400, 268:510]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    diff = cv2.absdiff(gray, prev_gray)
    motion_score = diff.mean()
    motion_trace.append(motion_score)
    prev_gray = gray
    pbar.update(1)
pbar.close()
time = np.linspace(0, duration, len(motion_trace))


plt.plot(time, motion_trace)
plt.xlabel("Time(s)")
plt.ylabel("Motion score")
plt.title("Mouse movement over time")
plt.show()


