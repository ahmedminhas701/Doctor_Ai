# server.py (FIXED VERSION)
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import random
import os
import tempfile
from pydub import AudioSegment
from faster_whisper import WhisperModel
from typing import Dict
# from LastFile import MyBot,generate_pdf_report,ServiceHandler, translate_english, detect_and_clean_languages, get_language_code
from aboutModel import get_about_model_data

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uuid, os
# from LastFile import MyBot ,generate_pdf_report
# from LastFile import translate_english , translate


app = FastAPI(title="Doctor AI Backend")


# os.makedirs("reports", exist_ok=True)


# app.mount("/reports", StaticFiles(directory=r"D:\MediDiet ML\reports"), name="reports")

# -------------------- CORS --------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict this later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    return {"message": "Doctor AI is running 🚀"}







from LastProcess import (
    MyBot, ServiceHandler, model,
    report_vectors, diet_vectors, exercise_vectors, medicine_vectors,
    translate_english, translate
)

app = FastAPI()

# Store bot + service per session
sessions = {}

class MessageInput(BaseModel):
    session_id: Optional[str]
    message: str
    language: Optional[str] = "en"

REPORTS_DIR = r"D:\MediDiet ML\reports"
os.makedirs(REPORTS_DIR, exist_ok=True)
app.mount("/reports", StaticFiles(directory=REPORTS_DIR), name="reports")
app.mount("/files", StaticFiles(directory="data"), name="files")

@app.post("/chat")
def get_reply(user_input: MessageInput):
    # 1. Assign or reuse session
    session_id = user_input.session_id or str(uuid.uuid4())

    if session_id not in sessions:
        bot = MyBot()
        service_handler = ServiceHandler(
            model, report_vectors, diet_vectors, exercise_vectors, medicine_vectors,
            bot.categories["symptom"]   # disease handler reference
        )
        sessions[session_id] = {"bot": bot, "service": service_handler}

    bot = sessions[session_id]["bot"]
    service_handler = sessions[session_id]["service"]

    # 2. Translate input to English
    translated = translate_english(user_input.message)

    # 3. Decide whether to use service handler or bot
    if service_handler.service_type == "report" or "report" in translated.lower():
        response, _ = service_handler.handle(translated)
    else:
        response = bot.process(translated)

    # 4. Build report URL if report generated
    report_url = None
    if "Report generated successfully" in str(response):
        # Find the latest PDF actually generated
        pdf_files = [f for f in os.listdir(REPORTS_DIR) if f.endswith("_DoctorAI_Report.pdf")]
        if pdf_files:
            latest_pdf = max(
                [os.path.join(REPORTS_DIR, f) for f in pdf_files],
                key=os.path.getctime
            )
            report_url = f"http://192.168.100.63:8000/reports/{os.path.basename(latest_pdf)}"

        # 5. Translate back to original language
    if isinstance(response, (list, tuple)):
        reply_text = translate(response[0], user_input.language) if user_input.language != "en" else response[0]
        reply_image = response[1] if len(response) > 1 else None
    else:
        reply_text = translate(response, user_input.language) if user_input.language != "en" else response
        reply_image = None

    return {
        "reply_text": reply_text,
        "reply_image": reply_image,
        "report_url": report_url,
        "session_id": session_id,
        "language": user_input.language
    }




    

# app = FastAPI()

# # Store bot sessions
# sessions = {}

# class MessageInput(BaseModel):
#     session_id: Optional[str]
#     message: str
#     language: Optional[str] = "en"

    
# os.makedirs("reports", exist_ok=True)

# # Mount reports folder so files are accessible
# app.mount("/reports", StaticFiles(directory=r"D:\MediDiet ML\reports"), name="reports")



# @app.post("/chat")
# def get_reply(user_input: MessageInput):
#     # 1. Assign or reuse session
#     session_id = user_input.session_id or str(uuid.uuid4())
#     if session_id not in sessions:
#         sessions[session_id] = MyBot()
#     bot = sessions[session_id]

#     # # 2. Translate input to English
#     translated = translate_english(user_input.message)

#     # 3. Bot processes
#     response = bot.process(translated)

#     # 4. Check if response triggered PDF
#     report_url = None
#     if "Report generated successfully" in response:
#         report_url = f"http://192.168.100.63:8000/reports/{user_input.session_id}_DoctorAI_Report.pdf"

#     # 5. Translate back to original language
#     reply_text = translate(response, user_input.language) if user_input.language != "en" else response

#     return {
#         "reply": reply_text,
#         "report_url": report_url,
#         "session_id": session_id,
#         "language": user_input.language
#     }




@app.get("/about")
def about_model():
    return get_about_model_data()

taglines = [
    "Predicting...",
    "Diagnosing...",
    "Generating plan...",
    "Analyzing symptoms...",
    "Checking database..."
]

@app.get("/tagline")
def get_random_tagline():
    return {"tagline": random.choice(taglines)}


# -------------------- SPEECH TO TEXT (STT) - WHISPER --------------------
WHISPER_MODEL_SIZE = "small"
whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

@app.post("/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    language: str | None = None
):
    """Convert speech to text using Whisper"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Convert audio to WAV PCM 16kHz mono
        audio = AudioSegment.from_file(tmp_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        converted_path = tmp_path.replace(".wav", "_converted.wav")
        audio.export(converted_path, format="wav")

        # Transcribe with Whisper
        segments, info = whisper_model.transcribe(converted_path, language=language)
        result_text = " ".join([segment.text for segment in segments])

        # Cleanup
        os.remove(tmp_path)
        os.remove(converted_path)

        return {
            "text": result_text.strip(),
            "language": info.language
        }

    except Exception as e:
        return {"error": str(e)}