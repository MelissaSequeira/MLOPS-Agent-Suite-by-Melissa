
import os
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Literal
from src.ml_engine.training import train_models
from src.agents.data_agent import inspect_dataset


app = FastAPI(
    title="MLOps Agent Suite",
    description="An extensible AutoML and MLOps platform",
    version="1.0.0"
)

from pydantic import BaseModel, Field
from typing import Literal



class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str

    problem_type: Literal[
        "classification",
        "regression"
    ]

    algorithms: list[str] = ["all"]
    model_parameters: dict[str, dict] = {}

    tuning_enabled: bool = False
    n_iter: int = 10


UPLOAD_DIR = "data/uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Welcome to MLOps Agent Suite",
        "status": "Running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):

    # Validate file extension
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    # Generate unique filename
    dataset_id = str(uuid.uuid4())

    file_path = os.path.join(
        UPLOAD_DIR,
        dataset_id + ".csv"
    )

    try:
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                buffer.write(chunk)

        # Inspect dataset
        summary = inspect_dataset(file_path)

        return {
            "dataset_id": dataset_id,
            "filename": file.filename,
            "message": "Dataset uploaded successfully",
            "dataset_info": summary
        }

    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)

        raise HTTPException(
            status_code=400,
            detail=f"Dataset processing failed: {str(e)}"
        )
    finally:
        await file.close()

from src.ml_engine.training import train_models


@app.post("/train")
def train(request: TrainRequest):

    file_path = os.path.join(
        "data",
        "uploads",
        f"{request.dataset_id}.csv"
    )

    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    try:
        result = train_models(
            file_path=file_path,
            target_column=request.target_column,
            problem_type=request.problem_type,
            selected_algorithms=request.algorithms,
            model_parameters=request.model_parameters
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
