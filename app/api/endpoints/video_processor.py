from fastapi import APIRouter, HTTPException, status, UploadFile, File, Form
from pydantic import ValidationError
from typing import List

from ...schemas.video import VideoResponse
from ...services.video_service import process_video_and_create_collage

# Create an APIRouter instance
router = APIRouter(prefix="/video", tags=["video_processing"])


@router.post(
    "/process",
    response_model=VideoResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Process an uploaded video to extract objects and create a collage",
    description="Accepts a video file upload and a list of object classes to extract. It saves the object images and generates a collage.",
)
async def process_video(
    video_file: UploadFile = File(..., description="The video file to process."),
    target_classes: List[str] = Form(
        ..., description="A comma-separated list of object classes to extract."
    ),
    user_name: str = Form("default_user"),
    project_name: str = Form("default_project"),
) -> VideoResponse:
    """
    Processes an uploaded video, extracts objects, and creates a collage.

    - **video_file**: The uploaded video file.
    - **target_classes**: The list of classes to detect.
    - **user_name**: The user identifier for the output folder.
    - **project_name**: The project identifier for the output folder.
    """
    try:
        # Pass the UploadFile object directly to the service layer
        results: VideoResponse = await process_video_and_create_collage(
            video_file=video_file,
            target_classes=target_classes,
            user_name=user_name,
            project_name=project_name,
        )
        return results
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=e.errors()
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing the video: {str(e)}",
        )
