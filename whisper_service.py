import whisper
import os
import torch

class WhisperService:
    def __init__(self, model_size="small"):
        """
        Initialize Whisper model only once (optimized for CPU).
        """
        print("🔄 Loading Whisper model...")

        # Force CPU (avoids GPU detection delay)
        self.device = "cpu"

        # Load model directly on CPU
        self.model = whisper.load_model(model_size, device=self.device)

        print("✅ Whisper model loaded successfully!")

    def transcribe_audio(self, file_path: str) -> str:
        """
        Transcribe audio file to text (optimized).
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError("Audio file not found.")

            print("🎙 Transcribing audio...")

            
            result = self.model.transcribe(
                file_path,
                fp16=False,                
                language="en",              
                task="transcribe",          
                verbose=False
            )

            transcript = result.get("text", "").strip()

            print("✅ Transcription completed!")
            return transcript

        except Exception as e:
            print("❌ Error during transcription:", str(e))
            raise e
