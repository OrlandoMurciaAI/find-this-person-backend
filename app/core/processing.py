import os
import math
import cv2
import logging
from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Any, Tuple

logging.basicConfig(
    level=logging.INFO,  # <-- Aquí se establece el nivel de logging
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


def load_model(model_path: str = "yolov11n.pt"):
    """
    Loads the YOLO object detection model.

    Args:
        model_path (str): Path to the YOLO model file.

    Returns:
        YOLO: Loaded YOLO model.

    """

    try:
        logging.info(f"Loading model from {model_path}")
        return YOLO(model_path)
    except Exception as e:
        logging.error(f"Error loading model: {e}")
        raise


def get_video_metadata(video_path: str) -> Dict[str, Any]:
    """
    Extracts video metadata such as FPS, frame count, and duration.

    Args:
        video_path (str): Path to the video file.

    Returns:
        dict: Dictionary containing metadata. Returns None if the cannot be opened.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error(f"Cannot open video: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = frame_count / fps if fps > 0 else 0

    cap.release()
    return {"fps": fps, "frame_count": frame_count, "duration_sec": duration_sec}


def iou(boxA: Tuple, boxB: Tuple) -> float:
    """
    Computes Intersection over Union (IoU) between two bounding boxes.

    Args:
        boxA (tuple): (x1, y1, x2, y2)
        boxB (tuple): (x1, y1, x2, y2)

    Returns:
        float: IoU value.
    """
    xA = max(boxA[0], boxB[0])  # Extracts maximum coordinates between boxes
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


def _is_duplicate(
    current_bbox: Tuple, class_name: str, seen_objects: List, iou_threshold: float
) -> bool:
    """
    Checks if a detected object is a duplicate of a previously seen one.
    """
    for seen_class, seen_bbox in seen_objects:
        if class_name == seen_class and iou(current_bbox, seen_bbox) > iou_threshold:
            return True
    return False


def _save_object(
    frame: Any, box: Tuple, output_dir: Path, class_name: str, timestamp_sec: int
) -> str:
    """Crops the object from the frame and saves it as a PNG with added padding."""

    # Extract bounding box coordinates and add a padding
    x1, y1, x2, y2 = map(int, box)

    # Define the padding size in pixels
    padding = 20  # <-- You can adjust this value as needed

    # Apply padding and ensure coordinates don't go out of frame bounds
    h, w, _ = frame.shape
    x1_pad = max(0, x1 - padding)
    y1_pad = max(0, y1 - padding)
    x2_pad = min(w, x2 + padding)
    y2_pad = min(h, y2 + padding)

    # Crop the object with padding
    obj_crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]

    # If the crop is empty, handle the error gracefully
    if obj_crop.size == 0:
        logging.warning(f"Empty crop for object {class_name} at {timestamp_sec}s")
        return None

    save_path = str(output_dir / f"{class_name}_{timestamp_sec}s.png")
    cv2.imwrite(save_path, obj_crop)

    return save_path


def extract_objects(
    video_path: str,
    model: YOLO,
    target_classes: List[str],
    user_name: str,
    project_name: str,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.2,
) -> List[Dict[str, Any]]:
    """
    Extracts the first appearance of especific object classes from a video

    Args:
        video_path (str): Path to the video file.
        model (YOLO): Preloaded YOLO model.
        target_classes (list[str]): Classes to extract.
        user_name (str): User identifier for the output folder.
        project_name (str): Project identifier for the output folder.
        conf_threshold (float): Confidence threshold for detection.
        iou_threshold (float): IoU threshold for deduplication.

    Returns:
        list[dict]: Metadata of detected objects (id, class, first_seen_sec, saved_path).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error(f"Cannot open video: {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    records = []
    seen_objects = []

    output_dir = Path(f"{user_name}_{project_name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf_threshold, verbose=False)
        for result in results:
            for box, cls_id in zip(result.boxes.xyxy, result.boxes.cls):
                class_name = model.names[int(cls_id)]

                if class_name not in target_classes:
                    continue

                current_bbox = tuple(map(int, box))
                if _is_duplicate(current_bbox, class_name, seen_objects, iou_threshold):
                    continue

                timestamp_sec = int(frame_idx / fps)
                save_path = _save_object(
                    frame, box, output_dir, class_name, timestamp_sec
                )

                record = {
                    "id": len(records) + 1,
                    "class_name": class_name,
                    "first_seen_sec": timestamp_sec,
                    "saved_path": save_path,
                }
                records.append(record)
                seen_objects.append((class_name, current_bbox))

                logging.info(
                    f"Extracted {class_name} at {timestamp_sec}s -> {save_path}"
                )

        frame_idx += 1

    cap.release()
    return records


def create_collage(image_paths: list, collage_path: str):
    """
    Creates a collage from a list of image paths.
    """
    if not image_paths:
        return

    # Calculate grid dimensions
    n_images = len(image_paths)
    rows = math.ceil(math.sqrt(n_images))
    cols = math.ceil(n_images / rows)

    # Get dimensions for resizing and padding
    first_img = Image.open(image_paths[0])
    img_width, img_height = first_img.size
    padding = 10

    # Calculate collage dimensions
    collage_width = cols * (img_width + padding) + padding
    collage_height = rows * (img_height + padding) + padding

    # Create a new blank image for the collage in RGB mode
    collage = Image.new("RGB", (collage_width, collage_height), "black")

    x, y = padding, padding

    for img_path in image_paths:
        try:
            img = Image.open(img_path)

            # Convert the image to RGB mode to avoid paste() errors
            # This is crucial for handling images with an alpha channel (RGBA)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Paste the image onto the collage
            collage.paste(img, (x, y))

            # Update coordinates for the next image
            x += img_width + padding
            if x >= collage_width - padding:
                x = padding
                y += img_height + padding

        except Exception as e:
            logging.error(f"Error processing image {img_path} for collage: {e}")
            continue

    # Save the final collage
    collage.save(collage_path)
    logging.info(f"Collage created successfully at {collage_path}")
