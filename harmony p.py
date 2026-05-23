import cv2
from ultralytics import YOLO
import pygame
import os
import time
import numpy as np

# ---------------- INITIALIZATION ----------------
model = YOLO("yolov8n.pt")
pygame.mixer.init()

cap = cv2.VideoCapture(0)

# ---------------- HEATMAP STORAGE ----------------
heatmap_points = []
heatmap_size = (480,640)

# ---------------- STATISTICS ----------------
cleanup_times = []
longest_trash_time = 0

# ---------------- SOUND ----------------
def play_sound(file):

    if os.path.exists(file):
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.load(file)
            pygame.mixer.music.play()

# ---------------- HEATMAP ----------------
def generate_heatmap():

    heatmap = np.zeros(heatmap_size)

    current_time = time.time()

    for (x,y,start_time) in heatmap_points:

        duration = current_time - start_time

        # time based weighting
        if duration < 15:
            weight = 1
        elif duration < 20:
            weight = 6
        else:
            weight = 12

        if 0 <= x < heatmap_size[1] and 0 <= y < heatmap_size[0]:
            heatmap[y][x] += weight

    heatmap_blur = cv2.GaussianBlur(heatmap,(61,61),0)

    heatmap_norm = cv2.normalize(
        heatmap_blur,None,0,255,cv2.NORM_MINMAX
    ).astype(np.uint8)

    colored = cv2.applyColorMap(heatmap_norm,cv2.COLORMAP_JET)

    return colored

# ---------------- DASHBOARD ----------------
def create_dashboard(state,trash_count,cleanups,current_time):

    dashboard = np.zeros((420,520,3),dtype=np.uint8)

    avg_cleanup = np.mean(cleanup_times) if cleanup_times else 0

    cv2.putText(dashboard,"HARMONY ANALYTICS",(90,40),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)

    cv2.putText(dashboard,f"STATE: {state}",(30,100),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)

    cv2.putText(dashboard,f"TOTAL TRASH: {trash_count}",(30,150),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)

    cv2.putText(dashboard,f"CLEANUPS: {cleanups}",(30,190),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),1)

    cv2.putText(dashboard,f"AVG CLEANUP TIME: {avg_cleanup:.2f}s",(30,230),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)

    cv2.putText(dashboard,f"LONGEST TRASH TIME: {longest_trash_time:.2f}s",(30,270),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)

    cv2.putText(dashboard,f"CURRENT TRASH TIME: {current_time:.2f}s",(30,310),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)

    cv2.putText(dashboard,"HEATMAP LEGEND",(30,360),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)

    cv2.putText(dashboard,"Blue <15s",(30,390),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)

    cv2.putText(dashboard,"Yellow 15-20s",(150,390),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)

    cv2.putText(dashboard,"Red >20s",(330,390),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)

    return dashboard

# ---------------- AI SYSTEM ----------------
class HarmonyHOL:

    def __init__(self):

        self.waste_ids=[39,41,45,67]
        self.bin_id=26

        self.trash_detected=0
        self.total_cleanups=0

        self.current_state="IDLE"
        self.trash_start_time=None

    def perception(self,frame):

        results=model.predict(frame,conf=0.4,verbose=False)

        person=None
        waste=None
        bin_loc=None

        for r in results:
            for box in r.boxes:

                cls=int(box.cls[0])
                coords=box.xyxy[0]

                center=(
                    int((coords[0]+coords[2])/2),
                    int((coords[1]+coords[3])/2)
                )

                if cls==0:
                    person=center

                elif cls in self.waste_ids:
                    waste=center

                elif cls==self.bin_id:
                    bin_loc=center

        return person,waste,bin_loc,results[0].plot()

    def update_logic(self,waste):

        global longest_trash_time

        if waste is not None:

            # store heatmap point with timestamp
            heatmap_points.append((waste[0],waste[1],time.time()))

            if len(heatmap_points) > 3000:
                heatmap_points.pop(0)

            if self.trash_start_time is None:

                self.trash_start_time=time.time()
                self.trash_detected+=1

                play_sound("trash_detected.mp3")

            duration=time.time()-self.trash_start_time

            if duration > 10 and self.current_state!="NUDGE":

                self.current_state="NUDGE"
                play_sound("nudge.mp3")

            if duration > longest_trash_time:
                longest_trash_time = duration

            return duration

        else:

            if self.trash_start_time is not None:

                cleanup_time=time.time()-self.trash_start_time

                cleanup_times.append(cleanup_time)

                self.total_cleanups+=1

                play_sound("thankyou.mp3")

            self.trash_start_time=None
            self.current_state="IDLE"

            return 0

# ---------------- MAIN ----------------

hol = HarmonyHOL()

while cap.isOpened():

    ret,frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame,(640,480))

    person,waste,bin_loc,visual = hol.perception(frame)

    duration = hol.update_logic(waste)

    # --------- TIMER ---------
    if waste:

        cv2.circle(visual,waste,6,(0,0,255),-1)

        cv2.putText(
            visual,
            f"{duration:.1f}s",
            (waste[0]+10,waste[1]-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255,255,255),
            2
        )

    if person:
        cv2.circle(visual,person,6,(0,255,0),-1)

    if bin_loc:
        cv2.circle(visual,bin_loc,6,(255,0,0),-1)

    # --------- HEATMAP ---------
    heatmap = generate_heatmap()

    # --------- DASHBOARD ---------
    dashboard = create_dashboard(
        hol.current_state,
        hol.trash_detected,
        hol.total_cleanups,
        duration
    )

    # --------- WINDOWS ---------
    cv2.imshow("HARMONY CAMERA",visual)
    cv2.imshow("TRASH HEATMAP",heatmap)
    cv2.imshow("AI ANALYTICS DASHBOARD",dashboard)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()