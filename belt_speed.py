
import cv2
import numpy as np

from config import (
    PIXELS_PER_METER,
    BELT_ROI_Y1,
    BELT_ROI_Y2
)


class BeltSpeedEstimator:

    def __init__(self, fps=30):

        self.fps = fps
        self.pixels_per_meter = PIXELS_PER_METER

        self.previous_gray = None

        self.speed = 0.0
        self.status = "INITIALIZING"

    def update(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        roi = gray[
            BELT_ROI_Y1:BELT_ROI_Y2,
            :
        ]

        if self.previous_gray is None:

            self.previous_gray = roi.copy()

            return 0.0, "INITIALIZING"

        # Detect feature points on previous belt image
        points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=250,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=5
        )

        if points is None or len(points) < 5:

            self.previous_gray = roi.copy()
            self.speed = 0.0
            self.status = "LOW CONFIDENCE"

            return self.speed, self.status

        # Track features in current frame
        new_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            roi,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3
        )

        if new_points is None or status is None:

            self.previous_gray = roi.copy()
            self.speed = 0.0
            self.status = "LOW CONFIDENCE"

            return self.speed, self.status

        valid = status.flatten() == 1

        old = points.reshape(-1, 2)[valid]
        new = new_points.reshape(-1, 2)[valid]

        if len(old) < 5:

            self.previous_gray = roi.copy()
            self.speed = 0.0
            self.status = "LOW CONFIDENCE"

            return self.speed, self.status

        # Horizontal displacement
        dx = new[:, 0] - old[:, 0]

        # Remove extreme tracking outliers
        valid_motion = np.abs(dx) < 15

        dx = dx[valid_motion]

        if len(dx) < 5:

            self.previous_gray = roi.copy()
            self.speed = 0.0
            self.status = "LOW CONFIDENCE"

            return self.speed, self.status

        # Median is robust against individual bad feature tracks
        displacement = float(np.median(dx))

        # Small displacement means the belt is stopped
        if abs(displacement) < 0.35:

            self.speed = 0.0
            self.status = "STOPPED"

        else:

            self.speed = (
                abs(displacement)
                * self.fps
                / self.pixels_per_meter
            )

            if self.speed < 0.75:
                self.status = "SLOW"

            else:
                self.status = "RUNNING"

        self.previous_gray = roi.copy()

        return self.speed, self.status
