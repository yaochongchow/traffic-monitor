"""
Lane Detection Module
Bird's-eye warp, color filtering, RANSAC line fitting, and temporal tracking.
"""

import cv2
import numpy as np
from collections import deque
from .perspective import PerspectiveTransform


class LaneDetector:
    def __init__(self, buffer_size=10, calibration_frames=30):
        self.calibration_frames = calibration_frames
        self.calib_count = 0
        self.calibrated = False
        self.road_values = deque(maxlen=calibration_frames)
        self.road_hsv_mean = None

        # RANSAC / search params
        self.search_margin = 55
        self.nwindows = 8
        self.minpix = 35
        self.min_lane_px = 45
        self.ransac_iters = 40
        self.ransac_thresh = 14.0
        self.fit_alpha = 0.28
        self.max_missed = 10
        self.rng = np.random.default_rng(42)
        self.line_top_ratio = 0.32
        self.hough_threshold = 18
        self.hough_min_len_ratio = 0.18
        self.hough_gap_ratio = 0.10

        # Lane search bands (ratio of frame width). These are tuned for the
        # cropped sample videos where the drive lane sits between the double
        # yellow and the inner bike-lane white line.
        self.left_range = (0.18, 0.42)
        self.right_range = (0.56, 0.82)
        self.left_top_range = (0.32, 0.62)
        self.right_top_range = (0.42, 0.74)

        # Plausibility (ratio of frame width)
        self.pair_bottom = (0.20, 0.56)
        self.pair_top = (0.06, 0.34)

        # State
        self.left_fit = self.right_fit = None
        self.left_missed = self.right_missed = 0
        self.left_line = self.right_line = None
        self.left_fit_q = deque(maxlen=buffer_size)
        self.right_fit_q = deque(maxlen=buffer_size)
        self.width_bot_q = deque(maxlen=buffer_size)
        self.width_top_q = deque(maxlen=buffer_size)

        self.perspective = PerspectiveTransform(
            src_ratios=np.float32([[.34,.16],[.78,.16],[.96,.98],[.18,.98]]),
            dst_ratios=np.float32([[.34,.02],[.68,.02],[.68,.98],[.34,.98]]),
        )

    # ── calibration ──────────────────────────────────────────────────────

    def _calibrate(self, frame):
        h, w = frame.shape[:2]
        roi = frame[int(h*.82):int(h*.95), int(w*.35):int(w*.65)]
        if roi.size:
            self.road_values.append(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), axis=(0,1)))
        self.calib_count += 1
        if self.calib_count >= self.calibration_frames:
            if self.road_values:
                self.road_hsv_mean = np.mean(self.road_values, axis=0)
            self.calibrated = True
            print("[INFO] Lane calibration complete")

    # ── preprocessing ────────────────────────────────────────────────────

    def _roi_mask(self, shape):
        h, w = shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts = np.array([[[int(w*.16),h-1],[int(w*.38),int(h*.18)],
                         [int(w*.80),int(h*.18)],[int(w*.98),h-1]]], np.int32)
        cv2.fillPoly(mask, pts, 255)
        return mask

    def _preprocess(self, image):
        """Separate left (yellow) and right (white) lane masks."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(2.0, (8,8)).apply(l)
        enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        hls = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        roi = self._roi_mask(image.shape)

        wl = max(int(self.road_hsv_mean[2]+35), 175) if self.road_hsv_mean is not None else 185
        white = cv2.inRange(hls, np.array([0,wl,0]), np.array([255,255,120]))
        yellow = cv2.inRange(hsv, np.array([12,70,90]), np.array([42,255,255]))

        sx = np.uint8(255 * np.abs(cv2.Sobel(gray, cv2.CV_64F,1,0,ksize=3)) /
                       max(np.max(np.abs(cv2.Sobel(gray, cv2.CV_64F,1,0,ksize=3))), 1))
        grad = cv2.inRange(sx, 30, 255)

        k_close, k_open = np.ones((5,5),np.uint8), np.ones((3,3),np.uint8)
        def refine(m):
            return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close), cv2.MORPH_OPEN, k_open)

        left_m = cv2.bitwise_and(refine(cv2.bitwise_or(yellow,
            cv2.bitwise_and(grad, cv2.inRange(hsv, np.array([10,30,50]), np.array([50,255,255]))))), roi)
        right_m = cv2.bitwise_and(refine(cv2.bitwise_or(white,
            cv2.bitwise_and(grad, cv2.inRange(hls, np.array([0,140,0]), np.array([255,255,150]))))), roi)

        h, w = image.shape[:2]
        cut = int(h * 0.08)
        left_m[:cut] = 0;  left_m[:, :int(w*.18)] = 0;  left_m[:, int(w*.54):] = 0
        right_m[:cut] = 0; right_m[:, :int(w*.50)] = 0;  right_m[:, int(w*.72):] = 0
        return left_m, right_m

    # ── pixel search ─────────────────────────────────────────────────────

    def _search_prior(self, warped, fit):
        if fit is None: return np.empty((0,2), np.float32)
        ny, nx = warped.nonzero()
        if not len(nx): return np.empty((0,2), np.float32)
        m = np.abs(nx - (fit[0]*ny + fit[1])) <= self.search_margin
        return np.column_stack((nx[m], ny[m])).astype(np.float32)

    def _sliding_window(self, warped, x_range):
        hist = np.sum(warped[warped.shape[0]//2:], axis=0)
        s, e = int(len(hist)*x_range[0]), int(len(hist)*x_range[1])
        if e <= s or hist[s:e].max() <= 0: return np.empty((0,2), np.float32)
        xc = int(np.argmax(hist[s:e]) + s)
        ny, nx = warped.nonzero()
        wh = max(warped.shape[0] // self.nwindows, 1)
        inds = []
        for w in range(self.nwindows):
            yl, yh = warped.shape[0]-(w+1)*wh, warped.shape[0]-w*wh
            idx = np.where((ny>=yl)&(ny<yh)&(nx>=xc-self.search_margin)&(nx<xc+self.search_margin))[0]
            inds.append(idx)
            if len(idx) > self.minpix: xc = int(np.mean(nx[idx]))
        inds = np.concatenate(inds) if inds else np.array([], np.int32)
        return np.column_stack((nx[inds], ny[inds])).astype(np.float32)

    # ── RANSAC fitting ───────────────────────────────────────────────────

    def _fit_endpoints(self, xb, xt, yb, yt):
        if abs(yb-yt) < 1: return None
        s = (xb-xt)/(yb-yt); return np.array([s, xb-s*yb], np.float64)

    def _has_support(self, pts, h):
        if pts is None or len(pts) < self.min_lane_px: return False
        y = pts[:,1]
        return (y.max()-y.min())/max(h,1) >= 0.30 and np.count_nonzero(y >= h*0.72) >= 18

    def _ransac_fit(self, pts, shape, side):
        h, w = shape[:2]
        if not self._has_support(pts, h): return None
        pts = np.asarray(pts, np.float64)
        x, y = pts[:,0], pts[:,1]
        best_mask, best_score = None, -1
        th = max(self.ransac_thresh, w*0.015)
        for _ in range(self.ransac_iters):
            i, j = self.rng.choice(len(pts), 2, replace=False)
            if abs(y[i]-y[j]) < 6: continue
            c = self._fit_endpoints(x[i], x[j], y[i], y[j])
            if c is None: continue
            inl = np.abs(x - (c[0]*y+c[1])) <= th
            if inl.sum() < self.min_lane_px: continue
            sc = np.sum(1 + y[inl]/max(y.max(),1))
            if sc > best_score: best_score, best_mask = sc, inl
        if best_mask is None: best_mask = np.ones(len(pts), bool)
        xi, yi = x[best_mask], y[best_mask]
        wt = 1 + (yi-yi.min())/max(np.ptp(yi),1)
        s, b = np.polyfit(yi, xi, 1, w=wt)
        if abs(s) > 0.22: return None
        bx = s*yi.max()+b
        if side == "left" and (bx > w*0.5 or bx < w*self.left_range[0]*0.85): return None
        if side == "right" and (bx < w*0.5 or bx > w*min(self.right_range[1]*1.1, 0.98)): return None
        return np.array([s, b], np.float64)

    # ── tracking ─────────────────────────────────────────────────────────

    def _smooth(self, fit, q):
        if fit is None: return None
        if not q: q.append(fit); return fit
        sm = (1-self.fit_alpha)*q[-1] + self.fit_alpha*fit; q.append(sm); return sm

    def _track(self, cur, prev, q, missed):
        if cur is not None: return self._smooth(cur, q), 0
        if prev is None or missed >= self.max_missed: return None, missed+1
        q.append(prev); return prev, missed+1

    # ── projection & validation ──────────────────────────────────────────

    def _project(self, fit, yb, yt, road_shape, crop_top):
        if fit is None: return None
        bird = np.array([[fit[0]*yb+fit[1], yb, fit[0]*yt+fit[1], yt]], np.float32)
        _, inv = self.perspective.get_matrices(road_shape)
        pts = cv2.perspectiveTransform(bird.reshape(1,2,2), inv)[0]
        return (int(pts[0,0]), int(pts[0,1]+crop_top), int(pts[1,0]), int(pts[1,1]+crop_top))

    def _in_band(self, line, w, side):
        if line is None: return False
        bx, tx = line[0]/w, line[2]/w
        if side == "left":
            return self.left_range[0] <= bx <= self.left_range[1] and self.left_top_range[0] <= tx <= self.left_top_range[1]
        return self.right_range[0] <= bx <= self.right_range[1] and self.right_top_range[0] <= tx <= self.right_top_range[1]

    def _plausible(self, L, R, w):
        if L is None or R is None: return False
        bw, tw = (R[0]-L[0])/w, (R[2]-L[2])/w
        return bw>0 and tw>0 and self.pair_bottom[0]<=bw<=self.pair_bottom[1] and self.pair_top[0]<=tw<=self.pair_top[1]

    def _infer_missing(self, lf, rf, yb, yt):
        if not self.width_bot_q: return lf, rf
        wb, wt = float(np.mean(self.width_bot_q)), float(np.mean(self.width_top_q))
        if lf is None and rf is not None:
            rb, rt = rf[0]*yb+rf[1], rf[0]*yt+rf[1]
            lf = self._fit_endpoints(rb-wb, rt-wt, yb, yt)
        elif rf is None and lf is not None:
            lb, lt = lf[0]*yb+lf[1], lf[0]*yt+lf[1]
            rf = self._fit_endpoints(lb+wb, lt+wt, yb, yt)
        return lf, rf

    # ── camera-space refinement ──────────────────────────────────────────

    def _fit_line_from_slope_intercept(self, slope, intercept, height, crop_top):
        yb, yt = height - 1, int(height * self.line_top_ratio)
        return (int(slope * yb + intercept), int(yb + crop_top), int(slope * yt + intercept), int(yt + crop_top))

    def _hough_line(self, mask, crop_top, frame_w, side):
        h, _ = mask.shape[:2]
        lines = cv2.HoughLinesP(
            mask,
            1,
            np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=max(int(h * self.hough_min_len_ratio), 25),
            maxLineGap=max(int(h * self.hough_gap_ratio), 12),
        )
        if lines is None:
            return None

        yb, yt = h - 1, int(h * self.line_top_ratio)
        candidates = []
        for seg in lines[:, 0, :]:
            x1, y1, x2, y2 = map(float, seg)
            if y2 > y1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            if abs(y1 - y2) < 12:
                continue

            slope = (x1 - x2) / (y1 - y2)
            intercept = x1 - slope * y1
            xb = slope * yb + intercept
            xt = slope * yt + intercept
            br = xb / frame_w
            tr = xt / frame_w

            if side == "left":
                valid = -3.5 < slope < -0.35 and self.left_range[0] <= br <= self.left_range[1] and self.left_top_range[0] <= tr <= self.left_top_range[1]
                pos_bonus = br
            else:
                valid = 0.35 < slope < 4.5 and self.right_range[0] <= br <= self.right_range[1] and self.right_top_range[0] <= tr <= self.right_top_range[1]
                pos_bonus = 1.0 - br

            if not valid:
                continue

            length = float(np.hypot(x2 - x1, y2 - y1))
            score = length * (1.0 + 0.7 * pos_bonus)
            candidates.append((score, slope, intercept))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        top = candidates[: min(8, len(candidates))]
        score_sum = sum(item[0] for item in top)
        slope = sum(item[1] * item[0] for item in top) / score_sum
        intercept = sum(item[2] * item[0] for item in top) / score_sum
        line = self._fit_line_from_slope_intercept(slope, intercept, h, crop_top)
        return line if self._in_band(line, frame_w, side) else None

    def _refine_line(self, mask, line, crop_top, w, side):
        ny, nx = mask.nonzero()
        if not len(nx): return None
        if line is not None:
            xb, yb, xt, yt = line
            yb -= crop_top; yt -= crop_top
            if abs(yb-yt) < 1: return None
            s = (xb-xt)/(yb-yt); b = xb - s*yb
            m = np.abs(nx - (s*ny+b)) <= 42
        else:
            rng = self.left_range if side == "left" else self.right_range
            m = (nx >= w*rng[0]) & (nx <= w*rng[1])
        pts = np.column_stack((nx[m], ny[m])).astype(np.float64)
        if not self._has_support(pts, mask.shape[0]): return None

        # Edge selection
        bands = np.linspace(0, mask.shape[0], 22, dtype=np.int32)
        sel = []
        for i in range(len(bands)-1):
            band = pts[(pts[:,1]>=bands[i])&(pts[:,1]<bands[i+1])]
            if len(band) < 6: continue
            sel.append([np.percentile(band[:,0], 94 if side=="left" else 6), np.median(band[:,1])])
        if len(sel) < 8: return None
        pts = np.array(sel, np.float64)

        x, y = pts[:,0], pts[:,1]
        best_mask, best_sc = None, -1
        for _ in range(self.ransac_iters):
            i, j = self.rng.choice(len(pts), 2, replace=False)
            if abs(y[i]-y[j]) < 12: continue
            c = self._fit_endpoints(x[i], x[j], y[i], y[j])
            if c is None: continue
            if side == "left" and c[0] >= -0.03: continue
            if side == "right" and c[0] <= 0.03: continue
            inl = np.abs(x-(c[0]*y+c[1])) <= 12
            if inl.sum() < self.min_lane_px: continue
            sc = np.sum(1+y[inl]/max(y.max(),1))
            if sc > best_sc: best_sc, best_mask = sc, inl
        if best_mask is None: best_mask = np.ones(len(pts), bool)
        xi, yi = x[best_mask], y[best_mask]
        wt = 1+(yi-yi.min())/max(np.ptp(yi),1)
        s, b = np.polyfit(yi, xi, 1, w=wt)
        if side == "left" and s >= -0.03: return None
        if side == "right" and s <= 0.03: return None
        yb, yt = mask.shape[0]-1, int(mask.shape[0]*self.line_top_ratio)
        ln = (int(s*yb+b), int(yb+crop_top), int(s*yt+b), int(yt+crop_top))
        return ln if self._in_band(ln, w, side) else None

    # ── main entry ───────────────────────────────────────────────────────

    def process(self, frame):
        h, w = frame.shape[:2]
        if not self.calibrated:
            self._calibrate(frame)

        crop_top = int(h * 0.30)
        road = frame[crop_top:]
        rh = road.shape[0]
        if rh < 40: return None, None

        left_m, right_m = self._preprocess(road)
        hough_left = self._hough_line(left_m, crop_top, w, "left")
        hough_right = self._hough_line(right_m, crop_top, w, "right")
        if self._in_band(hough_left, w, "left") and self._in_band(hough_right, w, "right") and self._plausible(hough_left, hough_right, w):
            self.left_line, self.right_line = hough_left, hough_right
            return self.left_line, self.right_line

        direct_left = self._refine_line(left_m, None, crop_top, w, "left")
        direct_right = self._refine_line(right_m, None, crop_top, w, "right")
        if self._in_band(direct_left, w, "left") and self._in_band(direct_right, w, "right") and self._plausible(direct_left, direct_right, w):
            self.left_line, self.right_line = direct_left, direct_right
            return self.left_line, self.right_line

        lw = self.perspective.warp(left_m, cv2.INTER_NEAREST)
        rw = self.perspective.warp(right_m, cv2.INTER_NEAREST)

        # Find pixels
        lp = self._search_prior(lw, self.left_fit)
        rp = self._search_prior(rw, self.right_fit)
        if len(lp) < self.min_lane_px: lp = self._sliding_window(lw, self.left_range)
        if len(rp) < self.min_lane_px: rp = self._sliding_window(rw, self.right_range)

        # RANSAC in bird's-eye
        lc = self._ransac_fit(lp, lw.shape, "left")
        rc = self._ransac_fit(rp, rw.shape, "right")

        # Track
        self.left_fit, self.left_missed = self._track(lc, self.left_fit, self.left_fit_q, self.left_missed)
        self.right_fit, self.right_missed = self._track(rc, self.right_fit, self.right_fit_q, self.right_missed)

        # Stabilize pair
        lf, rf = self._infer_missing(self.left_fit, self.right_fit, lw.shape[0]-1, int(lw.shape[0]*self.line_top_ratio))
        yb, yt = lw.shape[0]-1, int(lw.shape[0]*self.line_top_ratio)
        ll = self._project(lf, yb, yt, road.shape, crop_top)
        rl = self._project(rf, yb, yt, road.shape, crop_top)

        if self._in_band(ll,w,"left") and self._in_band(rl,w,"right") and self._plausible(ll,rl,w):
            # Update width history
            if lf is not None and rf is not None:
                bw = (rf[0]*yb+rf[1]) - (lf[0]*yb+lf[1])
                tw = (rf[0]*yt+rf[1]) - (lf[0]*yt+lf[1])
                if bw > 0 and tw > 0: self.width_bot_q.append(bw); self.width_top_q.append(tw)
            self.left_line, self.right_line = ll, rl

        # Camera-space refinement
        rl_ref = self._refine_line(left_m, self.left_line, crop_top, w, "left")
        rr_ref = self._refine_line(right_m, self.right_line, crop_top, w, "right")
        if rl_ref is None:
            rl_ref = hough_left
        if rr_ref is None:
            rr_ref = hough_right
        cl = rl_ref or self.left_line
        cr = rr_ref or self.right_line
        if self._in_band(cl,w,"left") and self._in_band(cr,w,"right") and self._plausible(cl,cr,w):
            self.left_line, self.right_line = cl, cr

        return self.left_line, self.right_line

    def draw(self, frame, left_line, right_line):
        out = frame.copy()
        if left_line and right_line:
            pts = np.array([[left_line[0],left_line[1]],[left_line[2],left_line[3]],
                            [right_line[2],right_line[3]],[right_line[0],right_line[1]]], np.int32)
            ov = out.copy(); cv2.fillPoly(ov, [pts], (0,120,0))
            out = cv2.addWeighted(ov, 0.3, out, 0.7, 0)
        for ln in (left_line, right_line):
            if ln: cv2.line(out, (ln[0],ln[1]), (ln[2],ln[3]), (0,0,255), 4)
        if not self.calibrated:
            cv2.putText(out, f"Calibrating... {int(self.calib_count/max(self.calibration_frames,1)*100)}%",
                        (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,165,255), 2)
        return out
