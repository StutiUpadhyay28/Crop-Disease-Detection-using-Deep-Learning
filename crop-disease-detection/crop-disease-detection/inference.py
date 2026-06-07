"""
Inference pipeline (OpenCV + TensorFlow).

This is the "production" path: images arrive as files (or frames from a camera),
OpenCV handles I/O and preprocessing, TensorFlow runs the forward pass, and
OpenCV draws the result back onto the image.

Key detail: OpenCV loads images as BGR, while the model was trained on RGB, so
we convert colour space explicitly. We do NOT normalise here — the model's first
layers handle backbone-specific preprocessing — which keeps the training and
inference pipelines perfectly consistent.

Usage:
    python inference.py --image path/to/leaf.jpg
    python inference.py --image leaf.jpg --annotate --output prediction.jpg
    python inference.py --dir path/to/folder
"""

import argparse
import json

import cv2
import numpy as np
import tensorflow as tf

import config


class CropDiseaseClassifier:
    def __init__(self, model_path=None, class_names_path=None):
        model_path = model_path or config.MODEL_PATH
        class_names_path = class_names_path or config.CLASS_NAMES_PATH

        self.model = tf.keras.models.load_model(model_path)
        with open(class_names_path) as f:
            self.class_names = json.load(f)

    # -- preprocessing --------------------------------------------------------
    def _preprocess(self, image_bgr):
        """BGR uint8 image (OpenCV) -> (1, H, W, 3) float32 batch in [0, 255]."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        # cv2.resize takes (width, height); config.IMG_SIZE is (height, width).
        resized = cv2.resize(rgb, (config.IMG_SIZE[1], config.IMG_SIZE[0]))
        return np.expand_dims(resized.astype("float32"), axis=0)

    # -- prediction -----------------------------------------------------------
    def predict(self, image):
        """Accepts a file path (str) or a BGR ndarray. Returns a result dict."""
        if isinstance(image, str):
            image_bgr = cv2.imread(image)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read image: {image}")
        else:
            image_bgr = image

        batch = self._preprocess(image_bgr)
        probs = self.model.predict(batch, verbose=0)[0]

        idx = int(np.argmax(probs))
        confidence = float(probs[idx])
        return {
            "label": self.class_names[idx],
            "confidence": confidence,
            "uncertain": confidence < config.CONFIDENCE_THRESHOLD,
            "probabilities": {
                name: float(p) for name, p in zip(self.class_names, probs)
            },
        }

    def top_k(self, image, k=3):
        result = self.predict(image)
        ranked = sorted(
            result["probabilities"].items(), key=lambda kv: kv[1], reverse=True
        )
        return ranked[:k]

    # -- visualisation --------------------------------------------------------
    def annotate(self, image_path, output_path=None):
        """Draw the prediction onto the image with OpenCV and save it."""
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        result = self.predict(image_bgr)
        label = result["label"].replace("___", " - ").replace("_", " ")
        text = f"{label}  ({result['confidence'] * 100:.1f}%)"
        colour = (0, 165, 255) if result["uncertain"] else (0, 200, 0)  # BGR

        h, w = image_bgr.shape[:2]
        scale = max(0.5, w / 900.0)
        thickness = max(1, int(scale * 2))
        (tw, th), base = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        cv2.rectangle(image_bgr, (0, 0), (tw + 20, th + base + 20), (0, 0, 0), -1)
        cv2.putText(
            image_bgr, text, (10, th + 12),
            cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA,
        )

        if output_path:
            cv2.imwrite(output_path, image_bgr)
            print(f"Saved annotated image -> {output_path}")
        return image_bgr, result


def _pretty(name):
    return name.replace("___", " - ").replace("_", " ")


def main():
    parser = argparse.ArgumentParser(description="Crop disease inference")
    parser.add_argument("--image", help="Path to a single image")
    parser.add_argument("--dir", help="Path to a folder of images")
    parser.add_argument("--model", default=None, help="Path to a .keras model")
    parser.add_argument("--annotate", action="store_true",
                        help="Draw the prediction onto the image")
    parser.add_argument("--output", default="prediction.jpg",
                        help="Where to save the annotated image")
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.error("provide --image or --dir")

    clf = CropDiseaseClassifier(model_path=args.model)

    if args.image:
        if args.annotate:
            clf.annotate(args.image, args.output)
        result = clf.predict(args.image)
        flag = "  [uncertain]" if result["uncertain"] else ""
        print(f"\n{args.image}")
        print(f"  -> {_pretty(result['label'])}  "
              f"({result['confidence'] * 100:.1f}%){flag}")
        print(f"  Top-{args.topk}:")
        for name, p in clf.top_k(args.image, k=args.topk):
            print(f"     {_pretty(name):40s} {p * 100:5.1f}%")

    if args.dir:
        from pathlib import Path
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [p for p in Path(args.dir).rglob("*") if p.suffix.lower() in exts]
        print(f"\nClassifying {len(images)} images in {args.dir} ...")
        for p in sorted(images):
            r = clf.predict(str(p))
            flag = "  [uncertain]" if r["uncertain"] else ""
            print(f"  {p.name:45s} -> {_pretty(r['label']):35s} "
                  f"{r['confidence'] * 100:5.1f}%{flag}")


if __name__ == "__main__":
    main()
