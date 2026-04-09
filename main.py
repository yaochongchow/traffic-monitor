"""
Traffic Monitoring System
Combines: Perspective Transform (MP3), Lane Detection (MP6),
          Traffic Detection via YOLOv8 (COCO pretrained)

Usage:
    python main.py                          # webcam
    python main.py -f road_video.mp4        # video file
    python main.py -f video.mp4 --loop      # loop video

Toggle keys at runtime:
    p - Perspective warp (bird's-eye view)
    l - Lane detection
    t - Traffic detection (YOLOv8)
    f - FPS display
    q - Quit
"""

import cv2
import time
import math
import argparse
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Traffic Monitoring System")
    parser.add_argument("-f", "--file", type=str,
                        help="Path to input video file (default: webcam)")
    parser.add_argument("-o", "--out", type=str,
                        help="Output video filename")
    parser.add_argument("--loop", action="store_true",
                        help="Loop video playback continuously")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="Detection confidence threshold")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Load modules ---
    from modules.perspective import PerspectiveTransform
    from modules.lane_detection import LaneDetector
    from modules.sign_detection import SignDetector

    perspective = PerspectiveTransform()
    lane_detector = LaneDetector()
    sign_detector = SignDetector(confidence=args.conf)

    # --- Video source ---
    if args.file:
        vs = cv2.VideoCapture(args.file)
        if not vs.isOpened():
            print(f"[ERROR] Cannot open video file: {args.file}")
            sys.exit(1)
    else:
        vs = cv2.VideoCapture(0)
        if not vs.isOpened():
            print("[ERROR] Cannot access webcam.")
            sys.exit(1)

    time.sleep(1.0)
    width = int(vs.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vs.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Video writer
    out_writer = None
    if args.out:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_writer = cv2.VideoWriter(args.out, fourcc, 20.0, (width, height), True)

    # --- Toggle state ---
    enable_perspective = False
    enable_lanes = True
    enable_signs = True
    show_fps = True

    print("[INFO] Traffic Monitor running. Controls:")
    print("  p - Toggle perspective warp")
    print("  l - Toggle lane detection")
    print("  t - Toggle traffic detection")
    print("  f - Toggle FPS display")
    print("  q - Quit")

    prev_time = time.time()

    # --- Main loop ---
    while True:
        ret, frame = vs.read()
        if not ret:
            if args.loop and args.file:
                vs.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        display = frame.copy()

        # 1. Lane detection
        if enable_lanes:
            left_line, right_line = lane_detector.process(frame)
            display = lane_detector.draw(display, left_line, right_line)

        # 2. Traffic detection (YOLOv8 + tracking)
        if enable_signs:
            detections = sign_detector.process(frame)
            display = sign_detector.draw(display, detections)

        # 3. Perspective transform is a display toggle so CV modules
        # still operate on the original camera geometry.
        if enable_perspective:
            display = perspective.process(display)

        # FPS
        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 1e-5)
        prev_time = current_time

        if show_fps:
            cv2.putText(display, f"FPS: {math.ceil(fps)}", (10, height - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Status bar showing active modules
        modules_active = []
        if enable_perspective:
            modules_active.append("PERSP")
        if enable_lanes:
            modules_active.append("LANES")
        if enable_signs:
            modules_active.append("DETECT")
        status_text = " | ".join(modules_active) if modules_active else "ALL OFF"
        cv2.putText(display, status_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Write output
        if out_writer:
            out_writer.write(display)

        cv2.imshow("Traffic Monitor", display)

        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            enable_perspective = not enable_perspective
            print(f"[INFO] Perspective: {'ON' if enable_perspective else 'OFF'}")
        elif key == ord('l'):
            enable_lanes = not enable_lanes
            print(f"[INFO] Lane detection: {'ON' if enable_lanes else 'OFF'}")
        elif key == ord('t'):
            enable_signs = not enable_signs
            print(f"[INFO] Traffic detection: {'ON' if enable_signs else 'OFF'}")
        elif key == ord('f'):
            show_fps = not show_fps

    # Cleanup
    vs.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Traffic Monitor stopped.")


if __name__ == "__main__":
    main()
