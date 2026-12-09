
import cv2
import numpy as np
import random
import os

from config import WIDTH, HEIGHT, FPS, TOTAL_FRAMES, VIDEO_PATH

random.seed(42)

# Seven packages with uneven spacing
objects = []

initial_positions = [-600, -400, -200, 0, 200, 400, 600]

for x in initial_positions:

    objects.append({
        "x": x,
        "y": random.randint(215, 295),
        "w": random.randint(65, 95),
        "h": random.randint(45, 65),
        "color": random.choice([
            (160, 120, 80),
            (100, 150, 190),
            (180, 180, 150)
        ])
    })

# Moving conveyor surface features
belt_features = [
    (
        random.randint(0, WIDTH - 1),
        random.randint(190, 210),
        random.randint(3, 5)
    )
    for _ in range(250)
]

os.makedirs("videos", exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    VIDEO_PATH,
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video")


def get_lighting(frame_number):

    # Normal lighting
    if frame_number < 300:
        return 1.0, 0

    # Dim lighting
    elif 300 <= frame_number < 450:
        return 0.65, 0

    # Bright lighting
    elif 450 <= frame_number < 600:
        return 1.25, 15

    # Gradually changing lighting
    elif 900 <= frame_number < 1050:

        progress = (
            (frame_number - 900) / 149
        )

        brightness = 0.65 + (0.60 * progress)

        return brightness, 5

    # Return to normal lighting
    else:
        return 1.0, 0


belt_offset = 0

for frame_number in range(TOTAL_FRAMES):

    frame = np.full(
        (HEIGHT, WIDTH, 3),
        (55, 55, 55),
        dtype=np.uint8
    )

    # Conveyor belt
    cv2.rectangle(
        frame,
        (0, 180),
        (WIDTH, 390),
        (65, 65, 65),
        -1
    )

    # Conveyor speed changes
    if 600 <= frame_number < 750:
        current_speed = 1

    elif 1200 <= frame_number < 1300:
        current_speed = 0

    else:
        current_speed = 5

    belt_offset += current_speed

    # Conveyor texture
    for x in range(-40, WIDTH + 40, 40):

        position = (x + belt_offset) % WIDTH

        cv2.line(
            frame,
            (position, 185),
            (position, 385),
            (95, 95, 95),
            2
        )

    # Moving optical-flow features
    for index, (base_x, y, radius) in enumerate(belt_features):

        position = (base_x + belt_offset) % WIDTH

        shade = 125 if index % 2 == 0 else 25

        cv2.circle(
            frame,
            (position, y),
            radius,
            (shade, shade, shade),
            -1
        )

    # Belt boundaries
    cv2.line(
        frame,
        (0, 180),
        (WIDTH, 180),
        (170, 170, 170),
        5
    )

    cv2.line(
        frame,
        (0, 390),
        (WIDTH, 390),
        (170, 170, 170),
        5
    )

    # Moving packages
    for obj in objects:

        obj["x"] += current_speed

        if obj["x"] > WIDTH:
            obj["x"] = -random.randint(180, 420)

        x = int(obj["x"])
        y = int(obj["y"])

        cv2.rectangle(
            frame,
            (x, y),
            (x + obj["w"], y + obj["h"]),
            obj["color"],
            -1
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + obj["w"], y + obj["h"]),
            (20, 20, 20),
            2
        )

        cv2.line(
            frame,
            (x + 10, y + 15),
            (x + obj["w"] - 10, y + 15),
            (40, 40, 40),
            2
        )

    # Apply simulated lighting conditions
    alpha, beta = get_lighting(frame_number)

    frame = cv2.convertScaleAbs(
        frame,
        alpha=alpha,
        beta=beta
    )

    # CCTV overlay
    cv2.putText(
        frame,
        f"CAM 01 | FRAME {frame_number}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Save frame
    writer.write(frame)

    if frame_number % 300 == 0:

        print(
            f"Generated frame: {frame_number} | "
            f"Lighting: alpha={alpha:.2f}, beta={beta}"
        )

writer.release()

print("--------------------------------")
print("Conveyor simulation generated successfully!")
print("Lighting scenarios added:")
print("1. Normal lighting")
print("2. Dim lighting")
print("3. Bright lighting")
print("4. Gradual lighting changes")
print("Video:", VIDEO_PATH)
