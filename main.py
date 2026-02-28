import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from whisper_service import WhisperService
from gemini_service import GeminiService

# ---------------------------
# FastAPI App Initialization
# ---------------------------

app = FastAPI(title="AI Study Generator API 🚀")

# Enable CORS (Allow React Frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ⚠️ Change to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Upload Folder Setup
# ---------------------------

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------
# Initialize Services (Load Once)
# ---------------------------

whisper_service = WhisperService(model_size="small")
gemini_service = GeminiService()

# ---------------------------
# Request Models
# ---------------------------

class TransformRequest(BaseModel):
    text: str
    language: str = "English"
    tone: str = "Formal"

# ---------------------------
# Routes
# ---------------------------

@app.get("/")
def home():
    return {"message": "AI Study Generator Backend Running 🚀"}


@app.post("/generate")
async def generate(file: UploadFile = File(...)):
    try:
        # Save uploaded file
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Step 1: Transcribe Audio
        transcript = whisper_service.transcribe_audio(file_path)

        # Step 2: Generate Study Material
        study_material = gemini_service.generate_study_material(transcript)

        # Delete file after processing
        os.remove(file_path)

        return {
            "success": True,
            "transcript": transcript,
            "study_material": study_material
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


@app.post("/transform")
async def transform_text(request: TransformRequest):
    try:
        transformed = gemini_service.transform_text(
            text=request.text,
            language=request.language,
            tone=request.tone
        )

        return {
            "success": True,
            "transformed_text": transformed
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000))
    )