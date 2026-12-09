
import cv2
import os

from config import (
    VIDEO_PATH,
    OUTPUT_PATH,
    COUNTING_LINE,
    BELT_ROI_Y1,
    BELT_ROI_Y2
)

from detector import ObjectDetector
from tracker import CentroidTracker
from speed_estimator import SpeedEstimator
from belt_speed import BeltSpeedEstimator


def rectangles_overlap(rect1, rect2):

    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2

    return not (
        x1 + w1 <= x2 or
        x2 + w2 <= x1 or
        y1 + h1 <= y2 or
        y2 + h2 <= y1
    )


def draw_object_label(
    frame,
    label,
    x,
    y,
    w,
    h,
    occupied_labels
):

    height, width = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    padding = 5

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness
    )

    label_width = text_width + padding * 2
    label_height = text_height + baseline + padding * 2

    # Candidate positions: above, below, inside top and inside bottom
    candidates = [
        (x, y - label_height - 4),
        (x, y + h + 4),
        (x, y + 4),
        (x, y + h - label_height - 4)
    ]

    selected_position = None

    for candidate_x, candidate_y in candidates:

        candidate_x = max(
            0,
            min(candidate_x, width - label_width)
        )

        candidate_y = max(
            0,
            min(candidate_y, height - label_height)
        )

        candidate_rect = (
            candidate_x,
            candidate_y,
            label_width,
            label_height
        )

        # Avoid the dashboard area
        dashboard_rect = (10, 10, 450, 175)

        if rectangles_overlap(
            candidate_rect,
            dashboard_rect
        ):
            continue

        # Avoid overlapping another label
        overlaps = any(
            rectangles_overlap(
                candidate_rect,
                existing
            )
            for existing in occupied_labels
        )

        if not overlaps:

            selected_position = (
                candidate_x,
                candidate_y
            )

            occupied_labels.append(candidate_rect)
            break

    # Fallback if all candidate positions are occupied
    if selected_position is None:

        candidate_x = max(
            0,
            min(x, width - label_width)
        )

        candidate_y = max(
            0,
            min(y - label_height - 4, height - label_height)
        )

        selected_position = (
            candidate_x,
            candidate_y
        )

        occupied_labels.append(
            (
                candidate_x,
                candidate_y,
                label_width,
                label_height
            )
        )

    label_x, label_y = selected_position

    # Draw dark label background
    cv2.rectangle(
        frame,
        (label_x, label_y),
        (
            label_x + label_width,
            label_y + label_height
        ),
        (25, 25, 25),
        -1
    )

    # Draw label border
    cv2.rectangle(
        frame,
        (label_x, label_y),
        (
            label_x + label_width,
            label_y + label_height
        ),
        (0, 255, 0),
        1
    )

    # Draw text
    cv2.putText(
        frame,
        label,
        (
            label_x + padding,
            label_y + text_height + padding
        ),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


def main():

    os.makedirs("output", exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Could not open input video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = ObjectDetector()
    tracker = CentroidTracker()
    object_speed = SpeedEstimator()
    belt_speed = BeltSpeedEstimator(fps=fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        print("Error: Could not create output video.")
        cap.release()
        return

    frame_number = 0
    total_count = 0

    diagnostic_frames = (
        300, 330,
        450, 480, 599,
        600, 630, 750, 780,
        900, 930, 975, 1049,
        1200, 1230, 1300, 1330,
        1500, 1800
    )

    print("Starting conveyor monitoring...")
    print("--------------------------------")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            timestamp = frame_number / fps

            # 1. Object detection
            detections, mask = detector.detect(frame)

            # 2. Object tracking and counting
            objects, total_count = tracker.update(detections)

            # 3. Individual object speed
            object_speeds = object_speed.update(
                objects,
                timestamp
            )

            # 4. Conveyor belt speed
            belt_value, belt_status = belt_speed.update(frame)

            # Count currently visible tracks
            visible_objects = {
                object_id: data
                for object_id, data in objects.items()
                if data["disappeared"] == 0
            }

            # Draw counting line
            cv2.line(
                frame,
                (COUNTING_LINE, 0),
                (COUNTING_LINE, height),
                (0, 255, 255),
                2
            )

            # Draw belt measurement region
            cv2.rectangle(
                frame,
                (0, BELT_ROI_Y1),
                (width, BELT_ROI_Y2),
                (255, 255, 0),
                1
            )

            # Dashboard background
            cv2.rectangle(
                frame,
                (10, 10),
                (450, 175),
                (30, 30, 30),
                -1
            )

            # Dashboard heading
            cv2.putText(
                frame,
                "GUARDEX AI | CONVEYOR MONITOR",
                (25, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            # Object count
            cv2.putText(
                frame,
                f"Objects Passed: {total_count}",
                (25, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

            # Visible object count
            cv2.putText(
                frame,
                f"Visible Objects: {len(visible_objects)}",
                (25, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2
            )

            # Belt speed
            cv2.putText(
                frame,
                f"Belt Speed: {belt_value:.2f} m/s",
                (25, 137),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            # Belt status
            status_color = (
                (0, 255, 0)
                if belt_status == "RUNNING"
                else (0, 165, 255)
                if belt_status == "SLOW"
                else (0, 0, 255)
                if belt_status == "STOPPED"
                else (255, 255, 255)
            )

            cv2.putText(
                frame,
                f"Status: {belt_status}",
                (25, 163),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                status_color,
                2
            )

            # Camera label
            cv2.putText(
                frame,
                "CAM 01",
                (width - 150, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # Keep track of occupied label positions
            occupied_labels = []

            # Draw only visible objects
            for object_id, data in visible_objects.items():

                x, y, w, h = data["bbox"]

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                speed = object_speeds.get(
                    object_id,
                    0.0
                )

                label = (
                    f"ID {object_id} | "
                    f"{speed:.2f} m/s"
                )

                draw_object_label(
                    frame,
                    label,
                    x,
                    y,
                    w,
                    h,
                    occupied_labels
                )

            # Save processed frame
            writer.write(frame)

            # Display processed video
            cv2.imshow(
                "Guardex AI - Conveyor Monitoring",
                frame
            )

            frame_number += 1

            # Diagnostic output
            if frame_number in diagnostic_frames:

                if object_speeds:
                    average_object_speed = (
                        sum(object_speeds.values())
                        / len(object_speeds)
                    )
                else:
                    average_object_speed = 0.0

                print(
                    f"Frame: {frame_number} | "
                    f"Count: {total_count} | "
                    f"Detections: {len(detections)} | "
                    f"Visible tracks: {len(visible_objects)} | "
                    f"Active speed estimates: {len(object_speeds)} | "
                    f"Avg object speed: "
                    f"{average_object_speed:.2f} m/s | "
                    f"Belt: {belt_value:.2f} m/s | "
                    f"Status: {belt_status}"
                )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print("--------------------------------")
    print("Conveyor monitoring completed.")
    print(f"Frames processed: {frame_number}")
    print(f"Final object count: {total_count}")
    print(f"Output video: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
