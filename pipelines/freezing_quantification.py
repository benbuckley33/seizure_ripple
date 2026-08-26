import sys
import os
sys.path.append(os.path.expanduser("~/Documents"))
from sleizure.functions.detect_movement import detect_movement
from sleizure.functions.freeze_thresholding import freeze_thresholding
from sleizure.functions.labeled_video import labeled_video

#day 1
animal_list = ['F059', 'F060', 'F061', 'F062','F063','F064','F065','F066','F067','F068','F069','F070','F071','F072','F073','F074',]
day = '2'


for animal in animal_list:
    motion_trace, fps = detect_movement(animal, day)
    final_bool = freeze_thresholding(animal, day, fps, motion_trace)
#labeled_video(animal, day, 1258, 6000, final_bool, fps)