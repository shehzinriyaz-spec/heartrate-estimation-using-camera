import cv2
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fft import fft

# ----------------------------
# Parameters
# ----------------------------
fs = 30  # Frames per second (approx)
buffer_size = 300  # 10 seconds of data (30 fps × 10 sec)

green_values = []

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)

# ----------------------------
# Bandpass Filter Function
# ----------------------------
def bandpass_filter(signal, low, high, fs):
    nyquist = 0.5 * fs
    low = low / nyquist
    high = high / nyquist
    b, a = butter(3, [low, high], btype='band')
    return filtfilt(b, a, signal)

# ----------------------------
# Main Loop
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        roi = frame[y:y+int(h/3), x:x+w]
        avg_color = np.mean(roi, axis=(0,1))

        green_values.append(avg_color[1])  # Store GREEN channel

        cv2.rectangle(frame,(x,y),(x+w,y+int(h/3)),(0,255,0),2)

    # Keep only last N samples
    if len(green_values) > buffer_size:
        green_values = green_values[-buffer_size:]

        signal = np.array(green_values)

        # 1️⃣ Remove DC Component
        signal = signal - np.mean(signal)

        # 2️⃣ Apply Bandpass Filter
        filtered = bandpass_filter(signal, 0.7, 4, fs)

        # 3️⃣ Apply FFT
        fft_values = np.abs(fft(filtered))
        freqs = np.fft.fftfreq(len(fft_values), 1/fs)

        # 4️⃣ Consider only positive frequencies
        positive_freqs = freqs[:len(freqs)//2]
        positive_fft = fft_values[:len(freqs)//2]

        # 5️⃣ Find dominant frequency
        peak_freq = positive_freqs[np.argmax(positive_fft)]

        # 6️⃣ Convert to BPM
        bpm = peak_freq * 60
        print("Heart Rate (BPM):", int(bpm))

        cv2.putText(frame, f"BPM: {int(bpm)}",
                    (50,50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,255,0), 2)

    cv2.imshow("Heart Rate Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()