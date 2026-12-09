
import cv2

from detector import ObjectDetector
from tracker import CentroidTracker

detector = ObjectDetector()
tracker = CentroidTracker()

cap = cv2.VideoCapture("videos/conveyor_demo.mp4")

if not cap.isOpened():
    print("Cannot open video!")
    exit()

print("Guardex Object Tracking Started!")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    detections, mask = detector.detect(frame)

    objects, total_count = tracker.update(detections)

    # Draw counting line
    cv2.line(
        frame,
        (tracker.counting_line, 180),
        (tracker.counting_line, 390),
        (0, 0, 255),
        2
    )

    # Draw tracking boxes and IDs
    for object_id, obj in objects.items():

        if obj["disappeared"] > 0:
            continue

        x, y, w, h = obj["bbox"]
        cx, cy = obj["centroid"]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (cx, cy),
            4,
            (255, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"ID: {object_id}",
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Display total count
    cv2.putText(
        frame,
        f"TOTAL COUNT: {total_count}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    cv2.imshow("Guardex - Object Tracking", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Final object count:", tracker.count)
