from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO(r"D:\final_ai\runs\detect\train8\weights\best.pt")

# Start Webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

print("Starting Webcam... Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h_img, w_img, _ = frame.shape

    # Run prediction with the settings that worked for your STOP and 80 signs
    # We use imgsz=416 to match your training exactly
    results = model.predict(source=frame, conf=0.25, imgsz=416, verbose=False)

    for r in results:
        for box in r.boxes:
            # Get coordinates, confidence, and class
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = model.names[cls]
            
            # --- SMART FILTERS ---
            # 1. Height Filter: Ignore things in the extreme bottom 15% (road/dashboard)
            if y1 > (h_img * 0.85):
                continue
                
            # 2. Shape Filter: Ignore very flat or very thin boxes (clouds/lines)
            w, h = x2 - x1, y2 - y1
            aspect_ratio = w / h
            if aspect_ratio > 1.5 or aspect_ratio < 0.4: 
                continue

            # --- DRAWING ---
            # Draw green box for valid detections
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Label with Name and Confidence
            label = f"{name} {conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show the live feed
    cv2.imshow("Traffic Sign - Live Smart Filter", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()