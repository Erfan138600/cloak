# ============================================================
#   Invisibility Cloak 3.2 — Accurate Yellow Detection
#   Author: Erfan Alikhani
#   GitHub: @erfan-alikhani
# ============================================================
import cv2
import numpy as np
from collections import deque
import time
import json
import os


class InvisibilityCloak:
    """
    Invisibility Cloak 3.2
    -----------------------
    Author  : Erfan Alikhani
    License : MIT
    """
    SETTINGS_FILE = "cloak_settings.json"
    AUTHOR = "Erfan Alikhani"

    def __init__(self, cam_id=0, w=1280, h=720):
        self.cap = cv2.VideoCapture(cam_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError("دوربین باز نشد! / Camera not opened!")

        # ---------- HSV range (wide for sensitivity) ----------
        self.h_min, self.h_max = 14, 42     # بازه‌ی گسترده‌تر برای زرد
        self.s_min, self.s_max = 55, 255    # حساسیت بیشتر (پایین‌تر = حساس‌تر)
        self.v_min, self.v_max = 55, 255

        # ---------- LAB range (yellow in OpenCV LAB: 0-255 scale) ----------
        # L بالا = روشن، a کمی بالای ۱۲۸ = گرایش زرد، b بالا = زردی قوی
        self.lab_lo = np.array([100, 115, 155])
        self.lab_hi = np.array([255, 155, 255])

        self.min_area = 1500          # پایین‌تر → حساس‌تر
        self.feather = 22
        self.smooth = 0.55
        self.glow_strength = 0.35
        self.load_settings()

        self.bg_buffer = deque(maxlen=45)
        self.background = None
        self.bg_f32 = None

        self.mask_prev = None
        self.confidence = 0.0
        self.conf_smooth = 0.3

        self.writer = None
        self.recording = False

        self.show_debug = False
        self.settings_open = False
        self.main_win = f"Invisibility Cloak 3.2 — {self.AUTHOR}"
        self.settings_win = "Settings — Erfan Alikhani"

        self.last_t = time.time()
        self.fps = 0.0
        self.k3 = np.ones((3, 3), np.uint8)
        self.k5 = np.ones((5, 5), np.uint8)

        print(f"⚡ Invisibility Cloak 3.2 — by {self.AUTHOR}")

    # ---------- Settings ----------
    def load_settings(self):
        if os.path.exists(self.SETTINGS_FILE):
            try:
                with open(self.SETTINGS_FILE) as f:
                    for k, v in json.load(f).items():
                        if hasattr(self, k):
                            setattr(self, k, v)
            except Exception:
                pass

    def save_settings(self):
        keys = ["h_min", "h_max", "s_min", "s_max", "v_min", "v_max",
                "min_area", "feather", "smooth", "glow_strength"]
        with open(self.SETTINGS_FILE, "w") as f:
            json.dump({k: getattr(self, k) for k in keys}, f, indent=2)
        print(f"✔ ذخیره شد — {self.AUTHOR}")

    # ---------- Detection (HSV + LAB fusion + hysteresis + multi-component) ----------
    def detect_yellow(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        # --- آستانه strict (اطمینان بالا) ---
        lo_s = np.array([self.h_min, self.s_min, self.v_min])
        hi_s = np.array([self.h_max, self.s_max, self.v_max])
        m_strict = cv2.inRange(hsv, lo_s, hi_s)

        # --- آستانه loose (پوشش بیشتر، شامل سایه/لبه) ---
        lo_l = np.array([max(0, self.h_min - 7),
                         max(0, self.s_min - 35),
                         max(0, self.v_min - 35)])
        hi_l = np.array([min(180, self.h_max + 7), 255, 255])
        m_loose = cv2.inRange(hsv, lo_l, hi_l)

        # --- LAB yellow (مستقل از نور) ---
        m_lab = cv2.inRange(lab, self.lab_lo, self.lab_hi)

        # ترکیب: strict بگیر | (loose بگیر و همزمان LAB هم تایید کن)
        combined = cv2.bitwise_or(
            m_strict,
            cv2.bitwise_and(m_loose, m_lab)
        )

        # تمیزکاری
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self.k3)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self.k5, iterations=2)

        # --- بزرگ‌ترین و دومین و سومین مؤلفه (برای دستمال چندتکه) ---
        n, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
        if n <= 1:
            return None

        areas = stats[1:, 4]
        order = np.argsort(areas)[::-1][:3]
        seed = np.zeros_like(combined)
        total = 0
        for idx in order:
            a = areas[idx]
            if a >= self.min_area * 0.25:
                seed[labels == idx + 1] = 255
                total += a

        if total < self.min_area:
            return None

        # --- Hysteresis: رشد seed داخل m_loose ---
        grown = seed.copy()
        for _ in range(15):
            d = cv2.dilate(grown, self.k3)
            new = cv2.bitwise_or(grown, cv2.bitwise_and(d, m_loose))
            if np.array_equal(new, grown):
                break
            grown = new

        # --- پر کردن حفره‌ها ---
        hh, ww = grown.shape
        flood = grown.copy()
        m2 = np.zeros((hh + 2, ww + 2), np.uint8)
        cv2.floodFill(flood, m2, (0, 0), 255)
        filled = cv2.bitwise_or(grown, cv2.bitwise_not(flood))

        # --- نرم کردن لبه‌ها ---
        filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, self.k5, iterations=1)
        return filled

    def build_background(self, frame, has_cloth):
        if has_cloth or self.background is not None:
            return
        self.bg_buffer.append(frame.astype(np.float32))
        if len(self.bg_buffer) >= 30:
            self.background = np.median(np.array(self.bg_buffer), axis=0).astype(np.uint8)
            self.bg_f32 = self.background.astype(np.float32)
            print("✔ پس‌زمینه آماده شد!")

    # ---------- Render ----------
    def render(self, frame, mask, fade):
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        alpha = np.clip(dist / max(1.0, float(self.feather)), 0.0, 1.0) ** 0.7
        alpha *= fade
        a3 = alpha[..., None]

        f = frame.astype(np.float32)
        out = f + (self.bg_f32 - f) * a3

        if self.glow_strength > 0.01:
            edges = cv2.Canny(mask, 50, 150)
            g = cv2.GaussianBlur(edges, (21, 21), 0).astype(np.float32)
            g *= (fade * self.glow_strength / 255.0)
            out += g[..., None] * np.array([0, 220, 255], np.float32)

        return np.clip(out, 0, 255).astype(np.uint8)

    # ---------- Settings window ----------
    @staticmethod
    def _noop(_): pass

    def open_settings(self):
        if self.settings_open: return
        cv2.namedWindow(self.settings_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.settings_win, 480, 340)
        cv2.imshow(self.settings_win, np.zeros((130, 460, 3), np.uint8))
        cv2.createTrackbar("H_min", self.settings_win, self.h_min, 180, self._noop)
        cv2.createTrackbar("H_max", self.settings_win, self.h_max, 180, self._noop)
        cv2.createTrackbar("S_min", self.settings_win, self.s_min, 255, self._noop)
        cv2.createTrackbar("V_min", self.settings_win, self.v_min, 255, self._noop)
        cv2.createTrackbar("MinArea", self.settings_win, self.min_area, 200000, self._noop)
        cv2.createTrackbar("Feather", self.settings_win, self.feather, 80, self._noop)
        cv2.createTrackbar("Glow%", self.settings_win, int(self.glow_strength * 100), 100, self._noop)
        self.settings_open = True
        print(f"⚙ تنظیمات باز شد — {self.AUTHOR}")

    def close_settings(self):
        if not self.settings_open: return
        try: cv2.destroyWindow(self.settings_win)
        except: pass
        self.settings_open = False

    def read_settings(self):
        if not self.settings_open: return
        try:
            h_min = cv2.getTrackbarPos("H_min", self.settings_win)
            h_max = cv2.getTrackbarPos("H_max", self.settings_win)
            self.h_min = h_min
            self.h_max = max(h_min + 1, h_max)
            self.s_min = cv2.getTrackbarPos("S_min", self.settings_win)
            self.v_min = cv2.getTrackbarPos("V_min", self.settings_win)
            self.min_area = max(200, cv2.getTrackbarPos("MinArea", self.settings_win))
            self.feather = max(1, cv2.getTrackbarPos("Feather", self.settings_win))
            self.glow_strength = cv2.getTrackbarPos("Glow%", self.settings_win) / 100.0
        except cv2.error:
            self.settings_open = False

    # ---------- HUD (with author watermark) ----------
    def draw_hud(self, img):
        now = time.time()
        dt = max(1e-6, now - self.last_t)
        self.last_t = now
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

        h, w = img.shape[:2]
        x1, y1, x2, y2 = w - 230, 10, w - 10, 125
        roi = img[y1:y2, x1:x2]
        if roi.size > 0:
            img[y1:y2, x1:x2] = (roi * 0.35).astype(np.uint8)

        cv2.putText(img, f"FPS {self.fps:4.1f}", (x1 + 10, y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        state = "ACTIVE" if self.confidence > 0.3 else "IDLE"
        color = (0, 255, 120) if state == "ACTIVE" else (150, 150, 150)
        cv2.putText(img, state, (x1 + 10, y1 + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if self.recording:
            cv2.circle(img, (x1 + 18, y1 + 82), 6, (0, 0, 255), -1)
            cv2.putText(img, "REC", (x1 + 30, y1 + 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # --- امضای نویسنده پایین-چپ ---
        cv2.putText(img, f"© {self.AUTHOR}", (15, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        return img

    def toggle_recording(self, frame):
        if not self.recording:
            h, w = frame.shape[:2]
            fname = f"cloak_{int(time.time())}.mp4"
            self.writer = cv2.VideoWriter(fname, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
            self.recording = True
            print(f"🔴 REC {fname}")
        else:
            if self.writer: self.writer.release()
            self.writer = None
            self.recording = False
            print("⏹ متوقف شد")

    # ---------- Main loop ----------
    def run(self):
        print("=" * 55)
        print(f"   INVISIBILITY CLOAK 3.2 — by {self.AUTHOR}")
        print("=" * 55)
        print("  SPACE:rebuild  R:reset  D:debug  T:tune  S:save")
        print("  V:record  P:snap  ESC:exit  +/-:MinArea  [ ]:Feather")
        print("=" * 55)

        for _ in range(20):
            self.cap.read()

        cv2.namedWindow(self.main_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.main_win, 1280, 720)

        while True:
            ok, frame = self.cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)

            self.read_settings()

            mask = self.detect_yellow(frame)
            has_cloth = mask is not None

            target = 1.0 if has_cloth else 0.0
            self.confidence = (self.confidence * (1 - self.conf_smooth) +
                               target * self.conf_smooth)

            if has_cloth:
                if self.mask_prev is not None and self.mask_prev.shape == mask.shape:
                    mask = cv2.addWeighted(mask, self.smooth,
                                           self.mask_prev, 1 - self.smooth, 0)
                self.mask_prev = mask.copy()
            else:
                mask = self.mask_prev if self.confidence > 0.02 else None

            self.build_background(frame, has_cloth)

            if (self.background is not None and mask is not None
                    and self.confidence > 0.02):
                fade = min(1.0, self.confidence * 1.5)
                output = self.render(frame, mask, fade)
            else:
                output = frame.copy()
                if self.background is None:
                    p = min(100.0, len(self.bg_buffer) / 30.0 * 100)
                    cv2.putText(output, f"Building bg {p:.0f}%", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    cv2.putText(output, "Yellow out of scene!", (30, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                else:
                    cv2.putText(output, "Show yellow cloth", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            output = self.draw_hud(output)
            if self.recording and self.writer:
                self.writer.write(output)

            cv2.imshow(self.main_win, output)
            if self.show_debug and mask is not None:
                cv2.imshow("Debug — Erfan Alikhani", mask)

            k = cv2.waitKey(1) & 0xFF
            if k == 27: break
            elif k == 32:
                self.bg_buffer.clear(); self.background = None; self.bg_f32 = None
                self.mask_prev = None; self.confidence = 0.0
                print("🔄 بازسازی پس‌زمینه")
            elif k in (ord('r'), ord('R')):
                self.bg_buffer.clear(); self.background = None; self.bg_f32 = None
                self.mask_prev = None; self.confidence = 0.0
            elif k in (ord('d'), ord('D')):
                self.show_debug = not self.show_debug
                if not self.show_debug:
                    try: cv2.destroyWindow("Debug — Erfan Alikhani")
                    except: pass
            elif k in (ord('t'), ord('T')):
                self.close_settings() if self.settings_open else self.open_settings()
            elif k in (ord('s'), ord('S')): self.save_settings()
            elif k in (ord('v'), ord('V')): self.toggle_recording(frame)
            elif k in (ord('p'), ord('P')):
                cv2.imwrite(f"cloak_{int(time.time())}.png", output)
                print("📸")
            elif k in (ord('+'), ord('=')):
                self.min_area = min(200000, self.min_area + 500)
                print(f"MinArea={self.min_area}")
            elif k == ord('-'):
                self.min_area = max(200, self.min_area - 500)
                print(f"MinArea={self.min_area}")
            elif k == ord('['):
                self.feather = max(1, self.feather - 2)
                print(f"Feather={self.feather}")
            elif k == ord(']'):
                self.feather = min(80, self.feather + 2)
                print(f"Feather={self.feather}")

        if self.writer: self.writer.release()
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    InvisibilityCloak().run()