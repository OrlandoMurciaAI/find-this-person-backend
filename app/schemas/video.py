from pydantic import BaseModel, Field


# Define the model fot the request
class VideoRequest(BaseModel):
    """
    Base model for the video processing request
    """

    video_url: str = Field(..., description="URL of the video to process")
    target_classes: list[str] = Field(
        ..., description="List of classes to extract from the video"
    )
    user_name: str = Field(
        "default_user", description="ID of the user who is processing the video"
    )
    project_name: str = Field(
        "default_project", description="Name of the project to which the video belongs"
    )


# Defining the model for every object extracted
class ObjectRecord(BaseModel):
    """
    Base model for every object extracted
    """

    id: int = Field(..., description="ID of the object")
    class_name: str = Field(..., description="Name of the class object")
    first_seen_sec: int = Field(
        ..., description="Timestamp of the first time the object was seen"
    )
    saved_path: str = Field(
        ..., description="Path where the image of the object was saved"
    )


# Defining the model for the response
class VideoResponse(BaseModel):
    """
    Base model for the response of the video processing
    """

    message: str = Field(..., description="Message of the state of the processing")
    extracted_objects: list[ObjectRecord] = Field(
        ..., description="List of objects extracted from the video"
    )
    collage_path: str = Field(..., description="Path where the collage image was saved")
