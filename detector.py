
import cv2
import numpy as np

from config import MIN_OBJECT_AREA


class ObjectDetector:

    def __init__(self):
        self.min_area = MIN_OBJECT_AREA

    def calculate_iou(self, box1, box2):

        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        left = max(x1, x2)
        top = max(y1, y2)
        right = min(x1 + w1, x2 + w2)
        bottom = min(y1 + h1, y2 + h2)

        intersection = max(0, right - left) * max(0, bottom - top)

        area1 = w1 * h1
        area2 = w2 * h2

        union = area1 + area2 - intersection

        if union == 0:
            return 0

        return intersection / union

    def remove_duplicate_boxes(self, detections):

        detections = sorted(
            detections,
            key=lambda box: box[2] * box[3],
            reverse=True
        )

        filtered = []

        for detection in detections:

            duplicate = False

            for existing in filtered:

                if self.calculate_iou(detection, existing) > 0.75:
                    duplicate = True
                    break

            if not duplicate:
                filtered.append(detection)

        return filtered

    def detect(self, frame):

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        lower = np.array([0, 35, 40])
        upper = np.array([180, 255, 255])

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

        # Conveyor region
        roi_mask = np.zeros_like(mask)
        roi_mask[195:380, :] = 255

        mask = cv2.bitwise_and(
            mask,
            roi_mask
        )

        # Remove small noise
        kernel = np.ones((3, 3), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        detections = []

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8
            )
        )

        for component_id in range(1, count):

            x = stats[component_id, cv2.CC_STAT_LEFT]
            y = stats[component_id, cv2.CC_STAT_TOP]
            w = stats[component_id, cv2.CC_STAT_WIDTH]
            h = stats[component_id, cv2.CC_STAT_HEIGHT]
            area = stats[component_id, cv2.CC_STAT_AREA]

            if area < self.min_area:
                continue

            if w < 25 or h < 20:
                continue

            component_mask = (
                labels[y:y + h, x:x + w] == component_id
            ).astype(np.uint8) * 255

            distance = cv2.distanceTransform(
                component_mask,
                cv2.DIST_L2,
                5
            )

            max_distance = distance.max()

            if max_distance <= 0:
                detections.append((x, y, w, h))
                continue

            _, sure_foreground = cv2.threshold(
                distance,
                0.45 * max_distance,
                255,
                cv2.THRESH_BINARY
            )

            sure_foreground = np.uint8(sure_foreground)

            marker_count, markers = cv2.connectedComponents(
                sure_foreground
            )

            # No useful split: retain original component
            if marker_count <= 2:
                detections.append((x, y, w, h))
                continue

            unknown = cv2.subtract(
                component_mask,
                sure_foreground
            )

            markers = markers + 1
            markers[unknown == 255] = 0

            crop = frame[y:y + h, x:x + w].copy()

            markers = cv2.watershed(
                crop,
                markers
            )

            split_detections = []

            for marker_id in range(2, marker_count + 1):

                region = np.uint8(markers == marker_id)

                region_area = cv2.countNonZero(region)

                if region_area < self.min_area:
                    continue

                contours, _ = cv2.findContours(
                    region,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                for contour in contours:

                    rx, ry, rw, rh = cv2.boundingRect(contour)

                    if rw < 40 or rh < 35:
                        continue

                    split_detections.append(
                        (x + rx, y + ry, rw, rh)
                    )

            if len(split_detections) >= 2:
                detections.extend(split_detections)
            else:
                detections.append((x, y, w, h))

        # Remove highly overlapping duplicate boxes
        detections = self.remove_duplicate_boxes(detections)

        return detections, mask
