import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        # Draw rectangle
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        # Forehead ROI (upper part of face)
        roi = frame[y:y+int(h/3), x:x+w]

        # Get average RGB values
        avg_color = np.mean(roi, axis=(0,1))

        print("R:", avg_color[2], 
              "G:", avg_color[1], 
              "B:", avg_color[0])

    cv2.imshow("RGB Extraction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()