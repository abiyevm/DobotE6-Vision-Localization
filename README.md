# Development of a Computer Vision and DOBOT E6 Robot Integration System for Object Localization

Source code for the Bachelor thesis *Development of a Computer Vision and DOBOT E6 Robot Integration System for Object Localization*.

- **Author:** Mahammadali Abiyev
- **Supervisor:** Dainius Balbonas
- **Institution:** Vilnius University Šiauliai Academy, Software Engineering (Robotic Systems)

## Overview

A fixed USB webcam observes a white A4 sheet carrying three printed shapes: a red circle, a green rectangle and a blue triangle. The system:

1. detects each shape and its centre in the camera image (OpenCV, HSV colour segmentation, contour analysis);
2. converts the pixel position to robot coordinates in millimetres using a planar homography;
3. moves the DOBOT Magician E6, equipped with a marker, to the centre and marks it;
4. photographs the sheet again, locates the ink dot and measures its distance from the shape centre.

Each trial is stored as one row in `results/trials.csv`.

## Requirements

**Hardware**

- DOBOT Magician E6 with a marker mounted as tool 2 (offset X 65 mm, Y 0 mm, Z 115 mm)
- USB webcam fixed above the work area (1920 × 1080)
- White A4 sheet fixed to the table, with printed coloured shapes
- Laptop connected to the robot controller by Ethernet

**Network**

| Device | Address |
| --- | --- |
| Laptop | 192.168.5.100 (mask 255.255.255.0) |
| Robot controller | 192.168.5.2 (dashboard port 29999) |

**Software**

- Python 3
- Packages listed in `requirements.txt` (`opencv-python`, `numpy`)

## Installation

```bash
git clone https://github.com/abiyevm/DobotE6-Vision-Localization.git
cd DobotE6-Vision-Localization
pip install -r requirements.txt
```

## Repository structure

| Path | Description |
| --- | --- |
| `vision.py` | Shape and centre detection (region of interest, HSV thresholds, contour analysis) |
| `mapping.py` | Fitting, saving, loading and applying the homography (`pixel_to_robot`) |
| `capture.py` | Live camera preview; saves a frame to `captures/frame_0.png` |
| `auto_calibrate.py` | Automatic calibration: the robot touches nine points and `mapping.json` is written |
| `move_to.py` | Moves the robot to a point (hover or touch) and saves or recalls the park position |
| `run_trial.py` | Runs one complete trial for one shape and records the result |
| `measure_mark.py` | Measures the ink dot in an existing before/after photo pair |
| `predict.py` | Shows the robot position for a pixel or for the known shapes, without moving the robot |
| `get_pose.py` | Reads the current robot pose; pressing Enter saves the marker position to `robot_dots.txt` |
| `robot_status.py` | Shows the robot state and tests the dashboard commands (no movement) |
| `robot_dots.txt` | Robot positions saved by `get_pose.py` (one per line, appended) |
| `mapping.json` | Calibration of this setup (pixel to robot) |
| `roi.json` | Region of interest: x 830, y 25, width 470, height 685 pixels |
| `park.json` | Joint angles of the park position (arm outside the camera view) |
| `results/trials.csv` | Trial results |
| `results/photos/` | Before and after photographs and the result figure of each trial |

`mapping.json`, `roi.json` and `park.json` are specific to the physical setup used in the thesis and must be recreated for a different camera or robot placement.

## Usage

> **Safety:** keep the emergency stop within reach. The robot must be powered on and enabled, and the area around the arm must be clear.

**1. Check the camera view**

```bash
python capture.py
```

**2. Save the park position** (move the arm out of the camera view first)

```bash
python move_to.py save_park
python move_to.py park
```

**3. Calibrate** (after fixing the camera, and again whenever the camera or the sheet moves)

```bash
python auto_calibrate.py
```

The script prints the fit error and the leave-one-out error, writes `mapping.json` and keeps the previous calibration as `mapping_old.json`.

**4. Run a trial**

```bash
python run_trial.py red      # or: green, blue
```

The program photographs the sheet, detects the shape, converts its centre to millimetres and asks for confirmation (`yes`). It then touches the centre, parks the arm, takes the second photograph, measures the error and appends one row to `results/trials.csv`.

**5. Offline analysis without the robot**

```bash
python run_trial.py green --photos before.png after.png
```

**6. Single touch**

```bash
python move_to.py X Y touch    # X, Y in robot millimetres
```

The target is checked against the working area (X −130 to 150 mm, Y −370 to −170 mm). The program stops on a robot error code, an unreached position, a target outside the working area or an object that has moved.

## Method

| Stage | Approach |
| --- | --- |
| Segmentation | Region of interest, 5 × 5 Gaussian blur, HSV conversion, one mask per colour (red hue 0–10 and 170–180, green 40–85, blue 95–135), morphological opening, minimum contour area 800 px |
| Shape classification | Circularity 4πA/P² > 0.85 is a circle; otherwise the contour is approximated (3 % of the perimeter): 3 corners is a triangle, 4 corners is a rectangle |
| Centre | Centroid of the filled contour (image moments) |
| Pixel to robot | Planar homography fitted by least squares to nine touched points (about 0.42 mm per pixel) |
| Marking | Joint move to 40 mm above the table, straight descent, touch at Z = −11.3 mm, ascent, park |
| Error measurement | Ink dot found by subtracting the "before" photo from the "after" photo (Gaussian σ = 0.5, difference threshold 14); error = distance from dot to shape centre in millimetres |

## Results file

`results/trials.csv` contains the columns:

`time, label, shape, cx, cy, mark_x, mark_y, dx_px, dy_px, error_mm, contrast, vision_ms, total_s, photos`

The columns are described in Table 3.1 of the thesis. The earliest rows were recorded with an earlier program version, so `vision_ms`, `total_s` and `photos` are empty there.

## Results summary

Six trials with automatic calibration (three shapes, two sessions): all shapes recognised, localization error 0.15–0.45 mm (mean 0.29 mm, RMSE 0.31 mm). The six trials are repeated measurements of three positions, so they describe repeatability, not accuracy over the whole working area. Details and limitations are in Chapter 4 of the thesis.
