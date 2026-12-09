

\# Guardex AI - Real-Time Conveyor Belt Monitoring



\## Project Overview



A lightweight computer vision application that monitors a conveyor belt using video input.



\## Features



\- Real-time object detection using OpenCV.

\- Centroid-based object tracking.

\- Unique tracking IDs.

\- Object counting using a virtual counting line.

\- Individual object speed estimation.

\- Conveyor belt speed estimation using Lucas-Kanade optical flow.

\- Conveyor status detection: RUNNING, SLOW and STOPPED.

\- Processed video recording.



\## Technologies



\- Python 3.11

\- OpenCV

\- NumPy

\- Computer Vision

\- Optical Flow



\## Installation



```bash

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



\## Generate Test Video



```bash

python generate\_video.py

```



\## Run Monitoring System



```bash

python main.py

```



\## Project Structure



\- generate\_video.py: Conveyor simulation.

\- detector.py: Object detection.

\- tracker.py: Object tracking and counting.

\- speed\_estimator.py: Individual object speed.

\- belt\_speed.py: Conveyor belt speed.

\- config.py: Configuration.

\- main.py: Complete monitoring application.



\## Calibration



The demonstration uses an illustrative calibration of 100 pixels per metre.



For real CCTV footage, physical camera calibration is required.



\## Output



Processed demo video:



output/guardex\_demo\_output.mp4



