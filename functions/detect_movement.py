import cv2
import numpy as np
import matplotlib.pyplot as plt
import subprocess
import json

def detect_movement(
    animal,
    day,
    frame_start = 0,
    frame_stop = None,
    base_path = '/media/ben3X/(F)Tone_Shock',
    x1_roi = 0,
    x2_roi = 1100,
    y1_roi = 1000,
    y2_roi = 1800,
    history = 500,
    var_thresh = 10
    ):
     #==================================
    #Extract FPS and duration
    #==================================
    print(f"Let's quantify {animal} freezing!")
    def get_video_info(filepath):
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=r_frame_rate:format=duration',
            '-of', 'json', filepath],
            capture_output=True, text=True
        )
        info = json.loads(result.stdout)
        duration = float(info['format']['duration'])
        num, denom = info['streams'][0]['r_frame_rate'].split('/')
        fps = float(num) / float(denom)
        return duration, fps
    duration, fps = get_video_info(f'{base_path}/Raw/{animal}/{animal}_Day{day}.MOV')
    print(f'Duration: {duration} Seconds, Fps: {fps}')
    #==================================
    #Set up MOG2 model
    #==================================
    mog = cv2.createBackgroundSubtractorMOG2(history, var_thresh) 
    video = cv2.VideoCapture(f'{base_path}/Raw/{animal}/{animal}_Day{day}.MOV')
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    if frame_stop is None:
        frame_stop = int(duration * fps)
    #==================================
    #Warm up MOG2 on first frames, without scoring
    #==================================
    warmup_frames = 100
    for i in range(warmup_frames):
        result, frame = video.read()
        if not result:
            break
        roi = frame[y1_roi:y2_roi, x1_roi:x2_roi]
        grayscale = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gblur = cv2.GaussianBlur(grayscale, (21,21), sigmaX=0)
        mog.apply(gblur)

    video.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    #==================================
    #Run MOG2
    #==================================
    motion_trace = []
    frame_num = 0
    while True:
        result, frame = video.read()
        if not result or frame_num > frame_stop:
            break
        roi = frame[y1_roi:y2_roi, x1_roi:x2_roi]
        grayscale = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gblur = cv2.GaussianBlur(grayscale, (21,21), sigmaX=0)
        mask = mog.apply(gblur)
        score = mask.sum() / 255 
        motion_trace.append(score)
        frame_num += 1
    motion_trace = np.array(motion_trace)
    return motion_trace, fps 
