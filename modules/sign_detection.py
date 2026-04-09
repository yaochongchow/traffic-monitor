"""
Traffic Detection Module
Uses YOLOv8 with a pretrained COCO model to detect traffic-relevant objects
(cars, trucks, buses, people, bicycles, motorcycles, traffic lights, stop signs).
"""

import cv2
import numpy as np
from ultralytics import YOLO


# COCO classes relevant to traffic
TRAFFIC_CLASSES = [0, 1, 2, 3, 5, 7, 9, 11]  # person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign


class SignDetector:
    def __init__(self, confidence=0.4, iou=0.5, skip_frames=3):
        """
        Args:
            confidence (float): Detection confidence threshold.
            iou (float): NMS IoU threshold.
            skip_frames (int): Run detection every N frames (reuse last result otherwise).
        """
        self.confidence = confidence
        self.iou = iou
        self.skip_frames = skip_frames
        self.frame_count = 0
        self.last_detections = []
        self.tracks = []
        self.next_track_id = 1
        self.track_iou_threshold = 0.30
        self.max_track_age = 4
        self.box_smooth_alpha = 0.35

        # Use nano model for speed
        print("[INFO] Loading YOLOv8n (COCO) for traffic detection")
        self.model = YOLO("yolov8n.pt")

        # Color map for different object types
        self.colors = {
            "stop sign": (0, 0, 255),
            "traffic light": (0, 255, 255),
            "car": (255, 200, 0),
            "truck": (255, 150, 0),
            "bus": (255, 100, 0),
            "person": (0, 255, 0),
            "bicycle": (0, 200, 100),
            "motorcycle": (200, 100, 0),
        }
        self.default_color = (0, 255, 0)

    def _bbox_iou(self, box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter_area
        return inter_area / max(union, 1)

    def _update_tracks(self, detections):
        matched_track_ids = set()
        updated_tracks = []

        for det in detections:
            det_box = np.array(det[:4], dtype=np.float32)
            det_conf = det[4]
            det_cls_id = det[5]
            det_name = det[6]

            best_idx = None
            best_iou = 0.0
            for idx, track in enumerate(self.tracks):
                if idx in matched_track_ids or track["cls_id"] != det_cls_id:
                    continue
                iou = self._bbox_iou(det_box, track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx is not None and best_iou >= self.track_iou_threshold:
                track = self.tracks[best_idx]
                track["bbox"] = (
                    (1.0 - self.box_smooth_alpha) * track["bbox"]
                    + self.box_smooth_alpha * det_box
                )
                track["confidence"] = max(det_conf, 0.7 * track["confidence"] + 0.3 * det_conf)
                track["age"] = 0
                track["hits"] += 1
                updated_tracks.append(track)
                matched_track_ids.add(best_idx)
            else:
                updated_tracks.append({
                    "id": self.next_track_id,
                    "bbox": det_box,
                    "confidence": det_conf,
                    "cls_id": det_cls_id,
                    "class_name": det_name,
                    "age": 0,
                    "hits": 1,
                })
                self.next_track_id += 1

        for idx, track in enumerate(self.tracks):
            if idx in matched_track_ids:
                continue
            track["age"] += 1
            if track["age"] <= self.max_track_age:
                updated_tracks.append(track)

        self.tracks = updated_tracks
        self.last_detections = self._tracks_to_detections()

    def _tracks_to_detections(self):
        detections = []
        for track in self.tracks:
            x1, y1, x2, y2 = track["bbox"].astype(int)
            detections.append([
                x1, y1, x2, y2,
                float(track["confidence"]),
                int(track["cls_id"]),
                track["class_name"],
                int(track["id"]),
            ])
        return detections

    def process(self, frame):
        """
        Run YOLOv8 inference on a frame (with frame skipping for speed).

        Args:
            frame (ndarray): Input BGR frame.

        Returns:
            detections: List of [x1, y1, x2, y2, confidence, class_id, class_name].
        """
        self.frame_count += 1

        # Skip frames: reuse last detections
        if self.frame_count % self.skip_frames != 0:
            return self.last_detections

        # Resize for faster inference
        h, w = frame.shape[:2]
        scale = 640 / max(h, w)
        if scale < 1.0:
            small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        else:
            small = frame
            scale = 1.0

        results = self.model(small, conf=self.confidence, iou=self.iou,
                             classes=TRAFFIC_CLASSES, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # Scale coords back to original frame size
                x1, y1, x2, y2 = int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale)
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]
                detections.append([x1, y1, x2, y2, conf, cls_id, class_name])

        self._update_tracks(detections)
        return self.last_detections

    def draw(self, frame, detections, thickness=2):
        """Draw bounding boxes and labels for detected objects."""
        output = frame.copy()
        for detection in detections:
            x1, y1, x2, y2, conf, cls_id, class_name = detection[:7]
            track_id = detection[7] if len(detection) > 7 else None
            color = self.colors.get(class_name, self.default_color)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
            label = f"{class_name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
            cv2.putText(output, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return output
