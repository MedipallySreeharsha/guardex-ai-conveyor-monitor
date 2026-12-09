
import cv2

from belt_speed import BeltSpeedEstimator

VIDEO_PATH = "videos/conveyor_demo.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Cannot open conveyor video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

belt_estimator = BeltSpeedEstimator(
    pixels_per_meter=100,
    fps=fps
)

print("Guardex Conveyor Belt Speed Monitoring Started!")

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    belt_speed, status = belt_estimator.update(frame)

    frame_count += 1

    # Display belt speed
    cv2.putText(
        frame,
        f"BELT SPEED: {belt_speed:.2f} m/s",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # Display conveyor status
    status_color = (
        (0, 0, 255) if status == "STOPPED"
        else (0, 165, 255) if status == "SLOW"
        else (0, 255, 0)
    )

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    # Highlight the optical flow measurement region
    cv2.rectangle(
        frame,
        (0, 190),
        (frame.shape[1], 210),
        (255, 0, 0),
        1
    )

    cv2.imshow(
        "Guardex - Conveyor Belt Speed",
        frame
    )

    if frame_count % 60 == 0:
        print(
            f"Frame: {frame_count} | "
            f"Speed: {belt_speed:.2f} m/s | "
            f"Status: {status}"
        )

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Belt speed testing completed.")
cv2.destroyAllWindows()
