
import math

from config import (
    COUNTING_LINE,
    MAX_TRACKING_DISTANCE,
    MAX_DISAPPEARED
)


class CentroidTracker:

    def __init__(self):

        self.next_object_id = 1
        self.objects = {}

        self.max_distance = min(MAX_TRACKING_DISTANCE, 55)
        self.max_disappeared = MAX_DISAPPEARED

        self.counting_line = COUNTING_LINE
        self.count = 0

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

        if union <= 0:
            return 0

        return intersection / union

    def update(self, detections):

        centroids = []

        for x, y, w, h in detections:

            cx = x + w // 2
            cy = y + h // 2

            centroids.append(
                (cx, cy, (x, y, w, h))
            )

        candidates = []

        # Match existing tracks with new detections
        for object_id, obj in self.objects.items():

            old_cx, old_cy = obj["centroid"]
            vx, vy = obj["velocity"]

            gap = obj["disappeared"] + 1

            predicted_x = old_cx + vx * gap
            predicted_y = old_cy + vy * gap

            old_bbox = obj["bbox"]

            for index, detection in enumerate(centroids):

                cx, cy, bbox = detection

                distance = math.hypot(
                    cx - predicted_x,
                    cy - predicted_y
                )

                vertical_distance = abs(
                    cy - predicted_y
                )

                # Reject unlikely matches
                if distance > self.max_distance:
                    continue

                if vertical_distance > 40:
                    continue

                overlap = self.calculate_iou(
                    old_bbox,
                    bbox
                )

                # Lower score means a better match
                score = (
                    distance
                    + vertical_distance * 0.4
                    - overlap * 15
                )

                candidates.append(
                    (score, object_id, index)
                )

        candidates.sort(key=lambda item: item[0])

        matched_objects = set()
        matched_detections = set()

        # Greedy one-to-one matching
        for score, object_id, index in candidates:

            if object_id in matched_objects:
                continue

            if index in matched_detections:
                continue

            cx, cy, bbox = centroids[index]

            obj = self.objects[object_id]

            previous_x, previous_y = obj["centroid"]

            gap = obj["disappeared"] + 1

            # Estimate object movement
            new_vx = (cx - previous_x) / gap
            new_vy = (cy - previous_y) / gap

            obj["velocity"] = (
                0.5 * obj["velocity"][0] + 0.5 * new_vx,
                0.5 * obj["velocity"][1] + 0.5 * new_vy
            )

            # Count object once when it crosses the line
            if (
                previous_x < self.counting_line
                and cx >= self.counting_line
                and not obj["counted"]
            ):

                self.count += 1
                obj["counted"] = True

                print(
                    f"Object ID {object_id} counted | "
                    f"Total: {self.count}"
                )

            obj["centroid"] = (cx, cy)
            obj["bbox"] = bbox
            obj["disappeared"] = 0

            matched_objects.add(object_id)
            matched_detections.add(index)

        # Update unmatched tracks
        for object_id in list(self.objects.keys()):

            if object_id not in matched_objects:

                self.objects[object_id]["disappeared"] += 1

                if (
                    self.objects[object_id]["disappeared"]
                    > self.max_disappeared
                ):

                    del self.objects[object_id]

        # Register new detections
        for index, detection in enumerate(centroids):

            if index in matched_detections:
                continue

            cx, cy, bbox = detection

            self.objects[self.next_object_id] = {
                "centroid": (cx, cy),
                "bbox": bbox,
                "velocity": (0.0, 0.0),
                "disappeared": 0,
                "counted": cx >= self.counting_line
            }

            self.next_object_id += 1

        return self.objects, self.count
