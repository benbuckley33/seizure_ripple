import cv2

def labeled_video(animal,
                day,
                start_frame, 
                end_frame, 
                final_bool, 
                fps,
                base_path = '/media/ben3X/(F)Tone_Shock'):
    video = cv2.VideoCapture(f'{base_path}/Raw/{animal}/{animal}_Day{day}.MOV')
    video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_frame = start_frame
    while current_frame <= end_frame:
        result, frame = video.read()
        if not result:
            break
        if final_bool[current_frame] == 0:
            label = 'MOVING'
        elif final_bool[current_frame] == 1:
            label = 'FREEZING'
        cv2.putText(frame, label, (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow('Freeze Labeling', frame)
        delay = int(1000 / fps)
        key = cv2.waitKey(delay)
        if key & 0xFF == ord('q'):
            break   
        current_frame += 1
    video.release()
    cv2.destroyAllWindows()