
import cv2
from detector import ObjectDetector

print("Starting Guardex Object Detection...")

detector = ObjectDetector()

cap = cv2.VideoCapture("videos/conveyor_demo.mp4")

if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit()

print("Video opened successfully!")

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video processing completed!")
        break

    detections, mask = detector.detect(frame)

    frame_count += 1

    print(
        f"Frame: {frame_count} | "
        f"Objects detected: {len(detections)}"
    )

    for x, y, w, h in detections:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Package",
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    cv2.imshow("Guardex Object Detection", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        print("Stopped by user")
        break

cap.release()
cv2.destroyAllWindows()

print("Total frames processed:", frame_count)
