import cv2
import numpy as np
import tensorflow as tf
import json

# Load model
interpreter = tf.lite.Interpreter(model_path="sign_language_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input details:", input_details)
print("Output details:", output_details)

# Load class labels
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

class_names = {v: k for k, v in class_indices.items()}
print("Classes:", class_names)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

print("✅ Camera running... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    print("Frame shape:", frame.shape)

    # ROI in CENTER (safe)
    x1 = w//2 - 112
    y1 = h//2 - 112
    x2 = w//2 + 112
    y2 = h//2 + 112

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        print("❌ ROI empty")
        continue

    cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)

    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = cv2.resize(roi_rgb, (224,224))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    print("Input tensor shape:", img.shape)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])
    pred_index = np.argmax(output)
    confidence = np.max(output)

    print("Raw output:", output)
    print("Prediction:", pred_index, confidence)

    label = f"{class_names[pred_index]} : {confidence:.2f}"

    cv2.putText(frame, label, (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0), 2)

    cv2.imshow("Camera", frame)
    cv2.imshow("ROI", roi)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()