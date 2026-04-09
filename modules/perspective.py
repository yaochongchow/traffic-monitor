"""
Perspective Transform Module (from Mini-Project 3)
Applies a bird's-eye view perspective warp to correct road camera angles.
"""

import cv2
import numpy as np


class PerspectiveTransform:
    def __init__(self, src_ratios=None, dst_ratios=None):
        # Source points: trapezoid covering the drivable area.
        self.src_ratios = np.float32(src_ratios if src_ratios is not None else [
            [0.18, 0.62],
            [0.82, 0.62],
            [0.98, 0.98],
            [0.02, 0.98],
        ])
        # Destination points: centered rectangle in bird's-eye space.
        self.dst_ratios = np.float32(dst_ratios if dst_ratios is not None else [
            [0.28, 0.02],
            [0.72, 0.02],
            [0.72, 0.98],
            [0.28, 0.98],
        ])

    def _scaled_points(self, frame_shape):
        height, width = frame_shape[:2]

        src = self.src_ratios.copy()
        src[:, 0] *= width
        src[:, 1] *= height

        dst = self.dst_ratios.copy()
        dst[:, 0] *= width
        dst[:, 1] *= height
        return src, dst

    def get_matrices(self, frame_shape):
        """Return forward and inverse perspective matrices for a frame shape."""
        src, dst = self._scaled_points(frame_shape)
        matrix = cv2.getPerspectiveTransform(src, dst)
        inverse = cv2.getPerspectiveTransform(dst, src)
        return matrix, inverse

    def warp(self, frame, flags=cv2.INTER_LINEAR):
        """Warp a frame into bird's-eye space."""
        height, width = frame.shape[:2]
        matrix, _ = self.get_matrices(frame.shape)
        return cv2.warpPerspective(frame, matrix, (width, height), flags=flags)

    def unwarp(self, frame, output_shape, flags=cv2.INTER_LINEAR):
        """Project a warped frame back into the original camera view."""
        height, width = output_shape[:2]
        _, inverse = self.get_matrices(output_shape)
        return cv2.warpPerspective(frame, inverse, (width, height), flags=flags)

    def process(self, frame):
        """Backward-compatible entry point used by the main app."""
        return self.warp(frame)
