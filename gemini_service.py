import os
import google.generativeai as genai
from dotenv import load_dotenv


class GeminiService:
    def __init__(self):
        """
        Initialize Gemini API with environment key.
        """
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("❌ GEMINI_API_KEY not found in .env file")

        genai.configure(api_key=api_key)

        # ⚡ Using Flash model for faster responses
        self.model = genai.GenerativeModel("gemini-2.5-flash")

        print("✅ Gemini model initialized successfully!")

    # ----------------------------------------------------
    # 🧠 GENERATE STUDY MATERIAL
    # ----------------------------------------------------
    def generate_study_material(self, transcript: str) -> str:
        """
        Send transcript to Gemini and return structured study content.
        """

        try:
            if not transcript.strip():
                raise ValueError("Transcript is empty.")

            print("🧠 Sending transcript to Gemini...")

            prompt = f"""
You are an expert academic assistant.

From the lecture transcript below, generate:

1. Structured Study Notes (with headings and bullet points)
2. 5 Important Descriptive Questions (exam-oriented)
3. 5 Multiple Choice Questions (4 options each + correct answer clearly marked)
4. 10 Flashcards in Q: / A: format

Formatting Rules:
- Use clean headings (NO ### or markdown symbols)
- Use proper bullet points
- Keep explanations clear and concise
- Separate each section clearly
- Do not include unnecessary commentary

Lecture Transcript:
{transcript}
"""

            response = self.model.generate_content(prompt)

            print("✅ Gemini content generated successfully!")

            return response.text.strip()

        except Exception as e:
            print("❌ Error while generating study material:", str(e))
            raise e

    # ----------------------------------------------------
    # 🌍 TRANSFORM TEXT (LANGUAGE + TONE CONTROL)
    # ----------------------------------------------------
    def transform_text(self, text: str, language: str, tone: str) -> str:
        """
        Transform text based on selected language and tone.
        """

        try:
            if not text.strip():
                raise ValueError("Text is empty.")

            print(f"🌍 Transforming text → Language: {language}, Tone: {tone}")

            tone_map = {
                "Normal": "Keep the explanation clear and structured.",
                "Simple": "Explain in very simple language like teaching a 12-year-old.",
                "Academic": "Use formal academic tone with precise terminology.",
                "Exam Focused": "Highlight key exam points and emphasize important concepts.",
                "Bullet Notes Only": "Convert everything strictly into bullet points only."
            }

            selected_tone_instruction = tone_map.get(
                tone,
                "Keep the explanation clear and structured."
            )

            prompt = f"""
You are an intelligent academic assistant.

Your task:
1. Translate the following study material into {language}.
2. Apply this tone style: {selected_tone_instruction}
3. Maintain structured headings and formatting.
4. Do NOT add extra commentary or introduction.

Study Material:
{text}
"""

            response = self.model.generate_content(prompt)

            print("✅ Text transformation completed successfully!")

            return response.text.strip()

        except Exception as e:
            print("❌ Error during text transformation:", str(e))
            raise e
