import cv2

# Open the default camera (0 = laptop webcam)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()   # read one frame from camera

    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("Camera", frame)  # show the frame in a window

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()