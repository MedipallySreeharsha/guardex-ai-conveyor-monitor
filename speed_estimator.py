
from config import PIXELS_PER_METER


class SpeedEstimator:

    def __init__(self):

        self.pixels_per_meter = PIXELS_PER_METER

        self.previous_positions = {}
        self.speeds = {}

        self.alpha = 0.25

    def update(self, objects, timestamp):

        current_speeds = {}

        for object_id, obj in objects.items():

            if obj["disappeared"] > 0:
                continue

            cx, cy = obj["centroid"]

            if object_id in self.previous_positions:

                old_x, old_time = self.previous_positions[object_id]

                dt = timestamp - old_time

                if dt > 0:

                    distance_pixels = abs(cx - old_x)

                    raw_speed = (
                        distance_pixels /
                        self.pixels_per_meter /
                        dt
                    )

                    if raw_speed <= 5:

                        previous_speed = self.speeds.get(
                            object_id,
                            raw_speed
                        )

                        smooth_speed = (
                            self.alpha * raw_speed
                            + (1 - self.alpha) * previous_speed
                        )

                        self.speeds[object_id] = smooth_speed

            self.previous_positions[object_id] = (
                cx,
                timestamp
            )

            if object_id in self.speeds:

                current_speeds[object_id] = self.speeds[object_id]

        # Remove old tracks
        active_ids = set(objects.keys())

        for object_id in list(self.previous_positions.keys()):

            if object_id not in active_ids:

                self.previous_positions.pop(object_id, None)
                self.speeds.pop(object_id, None)

        return current_speeds
