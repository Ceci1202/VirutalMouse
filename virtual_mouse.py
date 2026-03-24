import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Import updated mediapipe modules (IMPORTANT FIX)
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

# Screen size
screen_width, screen_height = pyautogui.size()

# Initialize hand detection
hands = mp_hands.Hands(max_num_hands=1)

# Webcam
cap = cv2.VideoCapture(0)

# Smoothening
prev_x, prev_y = 0, 0
smoothening = 5

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    h, w, c = img.shape

    # Convert to RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process image
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            lm_list = []

            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            # Draw landmarks
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            if len(lm_list) != 0:
                # Index finger tip
                x1, y1 = lm_list[8][1], lm_list[8][2]

                # Thumb tip
                x2, y2 = lm_list[4][1], lm_list[4][2]

                # Convert to screen coordinates
                screen_x = np.interp(x1, (0, w), (0, screen_width))
                screen_y = np.interp(y1, (0, h), (0, screen_height))

                # Smooth movement
                curr_x = prev_x + (screen_x - prev_x) / smoothening
                curr_y = prev_y + (screen_y - prev_y) / smoothening

                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

                # Distance for click
                distance = np.hypot(x2 - x1, y2 - y1)

                # Draw points
                cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)

                # Click action
                if distance < 40:
                    pyautogui.click()
                    cv2.putText(img, "CLICK", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 3)

    # Show webcam
    cv2.imshow("Virtual Mouse", img)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()