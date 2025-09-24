import cv2
import numpy as np

cap = cv2.VideoCapture(0)

lower_red = np.array([0, 100, 100])
upper_red = np.array([10, 255, 255])
lower_blue = np.array([100, 100, 100])
upper_blue = np.array([130, 255, 255])

ret, frame1 = cap.read()
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
gray1 = cv2.GaussianBlur(gray1, (21, 21), 0)

while True:
    ret, frame2 = cap.read()
    if not ret:
        break

    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.GaussianBlur(gray2, (21, 21), 0)

    delta_frame = cv2.absdiff(gray1, gray2)
    thresh = cv2.threshold(delta_frame, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_frame = frame2.copy()
    for contour in contours:
        if cv2.contourArea(contour) < 1000:  
            continue
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(motion_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    hsv_frame = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
    mask_red = cv2.inRange(hsv_frame, lower_red, upper_red)
    mask_blue = cv2.inRange(hsv_frame, lower_blue, upper_blue)
    mask_combined = cv2.bitwise_or(mask_red, mask_blue)
    filtered_frame = cv2.bitwise_and(frame2, frame2, mask=mask_combined)

    gray1 = gray2

    cv2.imshow("Flux Vidéo en Direct", frame2)
    cv2.imshow("Détection de Mouvement", motion_frame)
    cv2.imshow("Filtrage de Couleur (Rouge et Bleu)", filtered_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()