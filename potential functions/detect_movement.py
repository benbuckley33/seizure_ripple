import cv2
import numpy as np
import matplotlib.pyplot as plt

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
    #Set up MOG2 model
    #==================================
    mog = cv2.createBackgroundSubtractorMOG2(history, var_thresh)
    video = cv2.VideoCapture(f'{base_path}/Raw/{animal}_Day{day}.MOV')
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    if frame_stop is None:
        frame_stop = video.get(cv2.CAP_PROP_FRAME_COUNT)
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
        gblur = cv2.GaussianBlur(grayscale, [21,21], sigmaX=0)
        mask = mog.apply(gblur)
        score = mask.sum() / 255 
        motion_trace.append(score)
        frame_num += 1
    #==================================
    #PLOT
    #==================================
    save_path = f'{base_path}/Figures/{animal}_Day{day}'
    fps = video.get(cv2.CAP_PROP_FPS)
    time_axis = np.arange(len(motion_trace)) / fps

    fig = plt.figure()
    ax = fig.add_subplot(1,1,1)
    ax.plot(time_axis, motion_trace)
    ax.set_title(f'{animal} Day {day} Motion')
    ax.set_ylabel('Foregound pixels')
    ax.set_xlabel('Time (s)')
    fig.savefig(save_path)

