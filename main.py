"""Real-time background removal / replacement on CPU.

Pipeline:
    webcam (or video file) -> MediaPipe Selfie Segmenter (Tasks API)
    -> EMA smoothing of soft mask -> threshold + erode + feather
    -> alpha-composite over (blurred frame | solid color | image)
    -> show + (optional) write to file.

FPS is measured over PROCESSED frames (segmentation + post-processing
+ composite), not over capture/display loop.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    print("[ERROR] mediapipe is not installed. Run: pip install -r requirements.txt",
          file=sys.stderr)
    raise


# Official Google MediaPipe model hosting.
MODEL_URLS = {
    0: ("selfie_segmenter.tflite",
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
    1: ("selfie_segmenter_landscape.tflite",
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-time background removal / replacement on CPU "
                    "(MediaPipe Selfie Segmenter, Tasks API)."
    )
    p.add_argument("--source", type=str, default="0",
                   help="Webcam index (e.g. '0') or path to a video file. Default: 0")
    p.add_argument("--width", type=int, default=640, help="Capture width. Default: 640")
    p.add_argument("--height", type=int, default=480, help="Capture height. Default: 480")
    p.add_argument("--mode", type=str, default="blur",
                   choices=["color", "image", "blur"],
                   help="Background mode: color | image | blur. Default: blur")
    p.add_argument("--bg-color", type=str, default="0,177,64",
                   help="Background color B,G,R for --mode color. Default: 0,177,64 (green)")
    p.add_argument("--bg-image", type=str, default=None,
                   help="Path to background image for --mode image")
    p.add_argument("--blur-strength", type=int, default=55,
                   help="Gaussian blur kernel for --mode blur (forced odd). Default: 55")
    p.add_argument("--model", type=int, default=1, choices=[0, 1],
                   help="0 = square 256x256, 1 = landscape 256x144 (faster). Default: 1")
    p.add_argument("--model-path", type=str, default=None,
                   help="Override .tflite model path. By default the file is "
                        "auto-downloaded into ./models/ on first run.")
    p.add_argument("--infer-every", type=int, default=1,
                   help="Run segmentation every N frames; reuse last mask in between. Default: 1")
    p.add_argument("--ema", type=float, default=0.5,
                   help="Temporal smoothing of soft mask, 0..1 (0 = none). Default: 0.5")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Binarization threshold for the soft mask. Default: 0.5")
    p.add_argument("--erode", type=int, default=1,
                   help="Erode the binary mask by N pixels before feathering. "
                        "Suppresses background color bleed (halo) at silhouette edges. "
                        "0 to disable. Default: 1")
    p.add_argument("--feather", type=int, default=7,
                   help="Mask edge feathering kernel (odd, 0 to disable). Default: 7")
    p.add_argument("--mirror", action="store_true", help="Horizontally flip frames (selfie mode)")
    p.add_argument("--no-window", action="store_true", help="Headless mode (benchmarking)")
    p.add_argument("--record", type=str, default=None,
                   help="Write the output video to this path (e.g. out.mp4)")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after N processed frames (0 = unlimited). For benchmarking.")
    return p.parse_args()


def parse_color(s: str) -> tuple[int, int, int]:
    parts = s.split(",")
    if len(parts) != 3:
        raise ValueError(f"Bad color {s!r}, expected B,G,R")
    return tuple(max(0, min(255, int(x))) for x in parts)  # type: ignore[return-value]


def open_source(source: str, width: int, height: int) -> cv2.VideoCapture:
    if source.isdigit():
        backend = cv2.CAP_DSHOW if os.name == "nt" else 0
        cap = cv2.VideoCapture(int(source), backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source!r}")
    return cap


def prepare_bg_image(path: str, w: int, h: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot load background image: {path!r}")
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def ensure_model(model_id: int, override_path: str | None) -> str:
    if override_path:
        if not Path(override_path).is_file():
            raise FileNotFoundError(f"--model-path not found: {override_path}")
        return override_path

    fname, url = MODEL_URLS[model_id]
    here = Path(__file__).resolve().parent
    models_dir = here / "models"
    models_dir.mkdir(exist_ok=True)
    target = models_dir / fname

    if not target.is_file() or target.stat().st_size < 1024:
        print(f"[INFO] Downloading model {fname}")
        print(f"[INFO]   from {url}")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download {url}: {e}\n"
                f"Download it manually and pass --model-path <file>."
            ) from e
        print(f"[INFO] Saved to {target} ({target.stat().st_size/1024:.1f} KB)")
    return str(target)


def main() -> int:
    args = parse_args()

    model_path = ensure_model(args.model, args.model_path)
    cap = open_source(args.source, args.width, args.height)

    ok, frame = cap.read()
    if not ok or frame is None:
        print("[ERROR] Failed to read first frame from source.", file=sys.stderr)
        return 2
    if args.mirror:
        frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    bg_image: np.ndarray | None = None
    if args.mode == "image":
        if not args.bg_image:
            print("[ERROR] --bg-image is required when --mode image", file=sys.stderr)
            return 2
        bg_image = prepare_bg_image(args.bg_image, w, h)
    elif args.bg_image:
        bg_image = prepare_bg_image(args.bg_image, w, h)

    bg_color = parse_color(args.bg_color)

    writer: cv2.VideoWriter | None = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.record, fourcc, 25.0, (w, h))
        if not writer.isOpened():
            print(f"[WARN] Could not open writer for {args.record}, recording disabled.",
                  file=sys.stderr)
            writer = None

    seg_options = mp_vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        output_category_mask=False,
        output_confidence_masks=True,
    )
    segmenter = mp_vision.ImageSegmenter.create_from_options(seg_options)

    win = "Background Removal  [q=quit  b=blur  c=color  i=image  m=mirror]"
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, w, h)

    soft_mask: np.ndarray | None = None
    last_raw_mask: np.ndarray | None = None
    proc_times: deque[float] = deque(maxlen=120)
    fps_smoothed = 0.0
    frame_idx = 0
    mode = args.mode
    mirror = bool(args.mirror)
    infer_every = max(1, int(args.infer_every))
    ema = float(args.ema)
    thr = float(args.threshold)
    feather_k = int(args.feather)
    erode_px = max(0, int(args.erode))
    erode_kernel = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    if erode_px > 0 else None)

    bench_t0 = time.perf_counter()
    bench_frames = 0

    try:
        while True:
            t0 = time.perf_counter()

            if frame_idx > 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)

            # Segmentation (skip every N frames if requested).
            if frame_idx % infer_every == 0 or last_raw_mask is None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                seg_result = segmenter.segment(mp_image)
                # Selfie segmenter has 2 categories (0=background, 1=person);
                # take the foreground confidence map.
                cmasks = seg_result.confidence_masks
                fg_idx = 1 if len(cmasks) >= 2 else 0
                raw_mask = np.asarray(cmasks[fg_idx].numpy_view(), dtype=np.float32)
                last_raw_mask = raw_mask
            else:
                raw_mask = last_raw_mask  # type: ignore[assignment]

            # Temporal smoothing of the soft mask (EMA).
            if soft_mask is None or soft_mask.shape != raw_mask.shape:
                soft_mask = raw_mask.copy()
            else:
                soft_mask = ema * soft_mask + (1.0 - ema) * raw_mask

            # Threshold -> erode -> feather.
            # Erosion shifts the alpha boundary slightly inside the silhouette
            # so the soft edge composites against true person pixels rather
            # than against pixels already contaminated by background colour
            # (this removes the faint halo around the silhouette in blur mode).
            mask_u8 = np.where(soft_mask >= thr, 255, 0).astype(np.uint8)
            if erode_kernel is not None:
                mask_u8 = cv2.erode(mask_u8, erode_kernel, iterations=erode_px)
            if feather_k >= 3:
                k = odd(feather_k)
                mask_u8 = cv2.GaussianBlur(mask_u8, (k, k), 0)
            alpha = (mask_u8.astype(np.float32) / 255.0)[..., None]

            # Background.
            if mode == "blur":
                k = odd(args.blur_strength)
                bg = cv2.GaussianBlur(frame, (k, k), 0)
            elif mode == "image" and bg_image is not None:
                bg = bg_image
            else:
                bg = np.empty_like(frame)
                bg[:] = bg_color

            out = (frame.astype(np.float32) * alpha
                   + bg.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

            t1 = time.perf_counter()
            proc_times.append(t1 - t0)
            avg = sum(proc_times) / len(proc_times)
            fps = 1.0 / avg if avg > 0 else 0.0
            fps_smoothed = 0.9 * fps_smoothed + 0.1 * fps if fps_smoothed > 0 else fps

            label = (f"FPS: {fps_smoothed:5.1f}  "
                     f"res: {w}x{h}  "
                     f"mode: {mode}  "
                     f"infer/N: {infer_every}  "
                     f"model: {args.model}")
            cv2.rectangle(out, (0, 0), (w, 28), (0, 0, 0), -1)
            cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)

            if writer is not None:
                writer.write(out)

            if not args.no_window:
                cv2.imshow(win, out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("b"):
                    mode = "blur"
                elif key == ord("c"):
                    mode = "color"
                elif key == ord("i") and bg_image is not None:
                    mode = "image"
                elif key == ord("m"):
                    mirror = not mirror

            frame_idx += 1
            bench_frames += 1
            if args.max_frames and bench_frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        segmenter.close()

    total = time.perf_counter() - bench_t0
    if proc_times:
        avg = sum(proc_times) / len(proc_times)
        print()
        print("--- Benchmark ---")
        print(f"Resolution         : {w}x{h}")
        print(f"Mode               : {mode}")
        print(f"Model              : {args.model}  (0=square/256x256, 1=landscape/256x144)")
        print(f"infer-every        : {infer_every}")
        print(f"Frames processed   : {bench_frames}")
        print(f"Wall time          : {total:.2f} s")
        print(f"Avg latency / frame: {avg*1000:.1f} ms")
        print(f"Avg FPS (window)   : {1.0/avg:.2f}  (rolling window of {len(proc_times)} frames)")
        if total > 0:
            print(f"Avg FPS (overall)  : {bench_frames/total:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
