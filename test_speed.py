
import cv2

from detector import ObjectDetector
from tracker import CentroidTracker
from speed_estimator import SpeedEstimator

detector = ObjectDetector()
tracker = CentroidTracker()

# Simulation calibration:
# 100 pixels represent approximately 1 metre
speed_estimator = SpeedEstimator(
    pixels_per_meter=100
)

cap = cv2.VideoCapture("videos/conveyor_demo.mp4")

if not cap.isOpened():
    print("Cannot open conveyor video!")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

print("Guardex Object Speed Estimation Started!")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    detections, mask = detector.detect(frame)

    objects, total_count = tracker.update(detections)

    speeds = speed_estimator.update(
        objects,
        timestamp
    )

    # Draw counting line
    cv2.line(
        frame,
        (tracker.counting_line, 180),
        (tracker.counting_line, 390),
        (0, 0, 255),
        2
    )

    # Draw objects and their speeds
    for object_id, obj in objects.items():

        if obj["disappeared"] > 0:
            continue

        x, y, w, h = obj["bbox"]
        cx, cy = obj["centroid"]

        speed = speeds.get(object_id, 0.0)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"ID: {object_id} | {speed:.2f} m/s",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

    cv2.putText(
        frame,
        f"TOTAL COUNT: {total_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow("Guardex - Object Speed Monitoring", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Final object count:", tracker.count)
print("Video FPS:", fps)
