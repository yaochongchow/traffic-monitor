# Traffic Monitoring System

![Demo](demo_small.gif)

A combined real-time traffic monitoring pipeline for lane analysis, perspective correction, and traffic-object detection.

## Modules

| Module | Implementation | Description |
|--------|--------|-------------|
| Perspective Transform | OpenCV homography warp | Bird's-eye view warp for road camera correction |
| Lane Detection | Color filtering + geometric fitting | Bird's-eye warp, color filtering (yellow/white), RANSAC line fitting, temporal tracking with auto-calibration |
| Traffic Detection | YOLOv8 (COCO) | Detects cars, trucks, buses, people, bicycles, motorcycles, traffic lights, stop signs with IoU-based object tracking |

## Requirements

| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python` | >= 4.5 | Image processing, video I/O, edge detection, perspective transforms |
| `numpy` | >= 1.21 | Array operations, matrix math |
| `torch` | >= 1.9 | Deep learning backend (YOLOv8 inference) |
| `torchvision` | >= 0.10 | Model utilities |
| `ultralytics` | >= 8.0 | YOLOv8 object detection |
| `pandas` | >= 1.3 | Data handling (ultralytics dependency) |
| `matplotlib` | >= 3.3 | Visualization (ultralytics dependency) |
| `pyyaml` | >= 5.3 | Config parsing (ultralytics dependency) |
| `requests` | >= 2.23 | Model download |
| `tqdm` | >= 4.60 | Progress bars |
| `seaborn` | >= 0.11 | Visualization |

### Standard library (no install needed)

`argparse`, `collections`, `importlib`, `math`, `pathlib`, `sys`, `time`

## Pipeline

```
Camera/Video Frame
    |
    +--> [l] Lane Detection
    |         - Auto-calibrates road color over first 30 frames
    |         - Separates yellow (left) and white (right) lane masks
    |         - Bird's-eye warp -> sliding window search -> RANSAC fit
    |         - Temporal smoothing + missing lane inference
    |         - Camera-space refinement with edge selection
    |         - Draws lane overlay with green shaded driving area
    |
    +--> [t] Traffic Detection (YOLOv8n)
    |         - Detects: car, truck, bus, person, bicycle, motorcycle,
    |           traffic light, stop sign
    |         - IoU-based object tracking with smoothed bounding boxes
    |         - Frame skipping (every 3rd frame) for speed
    |
    +--> [p] Perspective Warp (bird's-eye display)
    |
    +--> Display with FPS + active module status bar
```

## Project Structure

```
traffic_monitor/
├── main.py                    # Main pipeline entry point
├── modules/
│   ├── __init__.py
│   ├── perspective.py         # Bird's-eye perspective transform
│   ├── lane_detection.py      # Lane detection with RANSAC + tracking
│   └── sign_detection.py      # YOLOv8 traffic detection + object tracking
├── test_videos/               # Sample test videos
├── requirements.txt
└── README.md
```
