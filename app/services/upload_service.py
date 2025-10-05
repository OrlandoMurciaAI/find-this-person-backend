# app/services/upload_service.py

import logging
import shutil
import tempfile
import os
from typing import Tuple

from fastapi import UploadFile


def save_uploaded_file_to_temp(upload_file: UploadFile) -> str:
    """
    Saves an uploaded file to a temporary location on the server.

    Args:
        upload_file (UploadFile): The file uploaded via FastAPI.

    Returns:
        str: The full path to the temporary file.

    Raises:
        IOError: If there's an error saving the file.
    """
    try:
        # Create a temporary file with a unique name
        suffix = os.path.splitext(upload_file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            # Copy the file content to the temporary file
            shutil.copyfileobj(upload_file.file, temp_file)
            temp_path = temp_file.name

        logging.info(
            f"File '{upload_file.filename}' saved to temporary path: {temp_path}"
        )
        return temp_path

    except Exception as e:
        logging.error(f"Error saving uploaded file: {e}")
        raise IOError("Failed to save the uploaded file to a temporary location.")
