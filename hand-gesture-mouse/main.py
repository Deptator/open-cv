import cv2
import mediapipe as mp
import pyautogui
import time
import math
import os
from datetime import datetime

# ---------------- SETTINGS ----------------
pyautogui.FAILSAFE = True

SMOOTH_FACTOR = 5
CLICK_COOLDOWN = 0.7
RIGHT_CLICK_COOLDOWN = 1
SCREENSHOT_COOLDOWN = 2
SCROLL_SPEED = 50
DRAG_HOLD_TIME = 0.4

# ---------------- INITIAL SETUP ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

prev_x, prev_y = 0, 0
last_click_time = 0
last_right_click_time = 0
last_screenshot_time = 0
drag_start_time = None
dragging = False

prev_time = 0

os.makedirs("screenshots", exist_ok=True)

print("\nSmart Hand Mouse Control System Started")
print("Press 'q' to quit")


# ---------------- HELPER FUNCTIONS ----------------
def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def fingers_up(hand_landmarks):
    tips = [8, 12, 16, 20]
    fingers = []

    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


def show_text(frame, text, y, color=(0, 255, 0)):
    cv2.putText(
        frame,
        text,
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )


# ---------------- CAMERA CHECK ----------------
if not cap.isOpened():
    print("Cannot open camera")
    exit()


# ---------------- MAIN LOOP ----------------
while True:
    success, frame = cap.read()

    if not success:
        print("Cannot receive frame")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    mode = "No Hand Detected"

    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            thumb = hand_landmarks.landmark[4]
            index = hand_landmarks.landmark[8]
            middle = hand_landmarks.landmark[12]
            ring = hand_landmarks.landmark[16]
            pinky = hand_landmarks.landmark[20]

            fingers = fingers_up(hand_landmarks)
            total_fingers = sum(fingers)

            thumb_index_dist = distance(thumb, index)
            thumb_middle_dist = distance(thumb, middle)

            # ---------------- CURSOR MOVEMENT ----------------
            if not dragging and thumb_index_dist > 0.05:
                screen_x = int(index.x * screen_w)
                screen_y = int(index.y * screen_h)

                smooth_x = prev_x + (screen_x - prev_x) / SMOOTH_FACTOR
                smooth_y = prev_y + (screen_y - prev_y) / SMOOTH_FACTOR

                pyautogui.moveTo(smooth_x, smooth_y, duration=0.01)

                prev_x, prev_y = smooth_x, smooth_y
                mode = "Cursor Mode"

            # ---------------- LEFT CLICK ----------------
            if thumb_index_dist < 0.04 and current_time - last_click_time > CLICK_COOLDOWN:
                pyautogui.click()
                last_click_time = current_time
                mode = "Left Click"

            # ---------------- RIGHT CLICK ----------------
            if thumb_middle_dist < 0.04 and current_time - last_right_click_time > RIGHT_CLICK_COOLDOWN:
                pyautogui.rightClick()
                last_right_click_time = current_time
                mode = "Right Click"

            # ---------------- SCROLL MODE ----------------
            if total_fingers == 4:
                mode = "Scroll Mode"

                if index.y < 0.4:
                    pyautogui.scroll(SCROLL_SPEED)
                    mode = "Scroll Up"

                elif index.y > 0.6:
                    pyautogui.scroll(-SCROLL_SPEED)
                    mode = "Scroll Down"

            # ---------------- SCREENSHOT ----------------
            if total_fingers == 0 and current_time - last_screenshot_time > SCREENSHOT_COOLDOWN:
                file_name = datetime.now().strftime("screenshots/screenshot_%Y-%m-%d_%H-%M-%S.png")
                pyautogui.screenshot(file_name)
                last_screenshot_time = current_time
                mode = "Screenshot Taken"

            # ---------------- DRAG AND DROP ----------------
            # Gesture: index and middle finger up only
            if fingers == [1, 1, 0, 0]:
                if drag_start_time is None:
                    drag_start_time = current_time

                if current_time - drag_start_time > DRAG_HOLD_TIME and not dragging:
                    pyautogui.mouseDown()
                    dragging = True

                mode = "Dragging"

            else:
                drag_start_time = None

                if dragging:
                    pyautogui.mouseUp()
                    dragging = False
                    mode = "Drag Released"

    # ---------------- STATUS PANEL ----------------
    cv2.rectangle(frame, (0, 0), (330, 120), (0, 0, 0), -1)
    show_text(frame, f"Mode: {mode}", 35, (0, 255, 0))
    show_text(frame, f"FPS: {int(fps)}", 70, (255, 255, 0))
    show_text(frame, "Press q to quit", 105, (255, 255, 255))

    cv2.imshow("Smart Hand Mouse Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()