from ultralytics import YOLO
import cv2

model = YOLO('best.pt')
cap = cv2.VideoCapture(0)

print("Live Camera start ho raha hai... Band karne ke liye 'q' dabana.")

while  cap.isOpened():
    success, frame = cap.read()
    if not success:
        print('camera nahi mila')
        break

    result = model.track(frame, persist=True, conf=0.2, tracker="botsort.yaml")
    annotated_frame = result[0].plot()

    cv2.imshow("Door & Window Stable Detector", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

