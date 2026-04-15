"""
Screen Observer - Captures what's happening on screen and feeds it to the brain.

When Claude is controlling the screen, this module watches and encodes the visual
activity into neural spike patterns so the brain learns from Claude's actions.
"""

import time
import threading
import numpy as np

try:
    from PIL import ImageGrab, Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


class ScreenObserver:
    """Captures screenshots and encodes them as visual features for the brain."""

    def __init__(self, feature_dim=256, capture_interval=1.0):
        self.feature_dim = feature_dim
        self.capture_interval = capture_interval  # seconds between captures
        self.active = False
        self._thread = None
        self._last_features = np.zeros(feature_dim, dtype=np.float32)
        self._last_capture_time = 0
        self._prev_frame = None
        self._motion_level = 0.0
        self._capture_count = 0

    def start(self):
        """Start screen observation in background thread."""
        if not HAS_PIL:
            print("[SCREEN] PIL not available - install Pillow for screen observation")
            return False
        if self.active:
            return True
        self.active = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print("[SCREEN] Screen observation started")
        return True

    def stop(self):
        """Stop screen observation."""
        self.active = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        print("[SCREEN] Screen observation stopped")

    def _capture_loop(self):
        """Background loop that captures and encodes screen periodically."""
        while self.active:
            try:
                self._capture_and_encode()
                self._capture_count += 1
            except Exception as e:
                print(f"[SCREEN] Capture error: {e}")
            time.sleep(self.capture_interval)

    def _capture_and_encode(self):
        """Capture a screenshot and encode it as neural features."""
        # Capture screen
        screenshot = ImageGrab.grab()

        # Downscale to small size for efficient processing
        small = screenshot.resize((64, 48), Image.LANCZOS)
        pixels = np.array(small, dtype=np.float32) / 255.0

        # Convert to grayscale
        gray = np.mean(pixels, axis=2)

        # Feature extraction
        features = np.zeros(self.feature_dim, dtype=np.float32)
        idx = 0

        # 1. Spatial intensity grid (16x12 = 192 features)
        grid = self._downsample_grid(gray, 16, 12)
        n = min(192, self.feature_dim)
        features[idx:idx + n] = grid.flatten()[:n]
        idx += n

        # 2. Edge detection (horizontal + vertical Sobel-like)
        if idx < self.feature_dim:
            edges_h = np.abs(np.diff(gray, axis=1)).mean(axis=1)
            edges_v = np.abs(np.diff(gray, axis=0)).mean(axis=0)
            n_edges = min(16, self.feature_dim - idx)
            edge_feats = np.concatenate([
                np.interp(np.linspace(0, 1, n_edges // 2), np.linspace(0, 1, len(edges_h)), edges_h),
                np.interp(np.linspace(0, 1, n_edges // 2), np.linspace(0, 1, len(edges_v)), edges_v),
            ])
            features[idx:idx + n_edges] = edge_feats[:n_edges]
            idx += n_edges

        # 3. Motion detection (difference from previous frame)
        if self._prev_frame is not None and idx < self.feature_dim:
            diff = np.abs(gray - self._prev_frame)
            self._motion_level = float(np.mean(diff))
            motion_grid = self._downsample_grid(diff, 8, 6)
            n_motion = min(48, self.feature_dim - idx)
            features[idx:idx + n_motion] = motion_grid.flatten()[:n_motion] * 3.0
            idx += n_motion

        self._prev_frame = gray.copy()

        # Normalize to [0, 1]
        max_val = np.max(features)
        if max_val > 0:
            features /= max_val

        self._last_features = features
        self._last_capture_time = time.time()

    def _downsample_grid(self, img, cols, rows):
        """Downsample image to a grid of average intensities."""
        h, w = img.shape
        cell_h, cell_w = h // rows, w // cols
        grid = np.zeros((rows, cols), dtype=np.float32)
        for r in range(rows):
            for c in range(cols):
                cell = img[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
                grid[r, c] = np.mean(cell)
        return grid

    def get_features(self):
        """Get latest screen features for brain input."""
        return self._last_features.copy()

    def get_state(self):
        """Get observer state for API."""
        return {
            "active": self.active,
            "available": HAS_PIL,
            "capture_count": self._capture_count,
            "motion_level": round(self._motion_level, 4),
            "last_capture_age": round(time.time() - self._last_capture_time, 1) if self._last_capture_time > 0 else -1,
        }
