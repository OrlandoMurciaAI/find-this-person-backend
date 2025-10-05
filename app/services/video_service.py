# app/services/video_service.py

import logging
import os
from typing import List, Dict, Any

from fastapi import UploadFile

# Import the new upload service
from .upload_service import save_uploaded_file_to_temp

from ..core.processing import (
    extract_objects,
    create_collage,
    load_model,
    get_video_metadata,
)
from ..schemas.video import VideoResponse, ObjectRecord


async def process_video_and_create_collage(
    video_file: UploadFile, target_classes: List[str], user_name: str, project_name: str
) -> VideoResponse:
    """
    Service layer to process an uploaded video, extract objects, and build a collage.
    """
    logging.info(f"Starting video processing for uploaded file: {video_file.filename}")

    # Step 1: Delegate file saving to the dedicated upload service
    temp_video_path = save_uploaded_file_to_temp(video_file)

    try:
        # Step 2: Pre-process and get video metadata
        video_metadata = get_video_metadata(temp_video_path)
        if not video_metadata:
            logging.error("Failed to get video metadata.")
            return VideoResponse(
                message="Error: Could not open or read video file.",
                extracted_objects=[],
                collage_path=None,
            )
        logging.info(f"Video metadata: {video_metadata}")

        # Step 3: Load the detection model
        model = load_model("yolov11n.pt")

        # Step 4: Extract objects from the video
        records_data: List[Dict[str, Any]] = extract_objects(
            temp_video_path, model, target_classes, user_name, project_name
        )

        if not records_data:
            logging.warning("No objects were extracted from the video.")
            return VideoResponse(
                message="No objects were extracted from the video.",
                extracted_objects=[],
                collage_path=None,
            )

        # Convert the list of dictionaries into a list of Pydantic models
        logging.info(f"Records data: {records_data}")
        extracted_objects = [
            ObjectRecord(
                id=record["id"],
                class_name=record["class_name"],
                first_seen_sec=record["first_seen_sec"],
                saved_path=record["saved_path"],
            )
            for record in records_data
        ]
        logging.info(extracted_objects)
        # Step 5: Create the collage from the extracted images
        image_paths = [r["saved_path"] for r in records_data]
        collage_output = f"{user_name}_{project_name}/collage.png"
        create_collage(image_paths, collage_output)

        # Step 6: Prepare and return the final response
        return VideoResponse(
            message="Video processed successfully.",
            extracted_objects=extracted_objects,
            collage_path=collage_output,
        )

    except Exception as e:
        logging.exception("An error occurred during video processing.")
        return VideoResponse(
            message=f"Error processing video: {str(e)}",
            extracted_objects=[],
            collage_path=None,
        )
    finally:
        # Step 7: Clean up the temporary video file
        os.remove(temp_video_path)
        logging.info(f"Temporary video file deleted: {temp_video_path}")
