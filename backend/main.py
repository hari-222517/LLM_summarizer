import os
import PyPDF2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai
from groq import Groq
from difflib import SequenceMatcher

load_dotenv()

app = FastAPI()

# CORS configuration
origins = [
    "http://localhost:8000",
    "http://localhost:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key Configuration
groq_api_key = os.getenv("GROQ_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize clients
groq_client = Groq(api_key=groq_api_key)
genai.configure(api_key=gemini_api_key)

class SummaryResponse(BaseModel):
    summary: str

class ComparisonResponse(BaseModel):
    groq_summary: str
    gemini_summary: str
    similarity_percentage: float

def get_gemini_summary(text_content: str):
    try:
        generation_config = {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 40,
        }
        model = genai.GenerativeModel('gemini-pro-latest', generation_config=generation_config)
        response = model.generate_content(f"Summarize the following text:\n\n{text_content}")
        return response.text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {str(e)}")

def get_groq_summary(text_content: str):
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": f"Summarize the following text:\n\n{text_content}",
                }
            ],
            model="llama-3.1-8b-instant",
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

def calculate_similarity(text1: str, text2: str) -> float:
    """Calculate similarity percentage between two texts using SequenceMatcher"""
    return SequenceMatcher(None, text1, text2).ratio() * 100

def read_pdf(file):
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading PDF file: {str(e)}")

@app.post("/summarize/", response_model=SummaryResponse)
async def summarize(
    model: str = Form(...),
    text: str = Form(None),
    file: UploadFile = File(None)
):
    if not text and not file:
        raise HTTPException(status_code=400, detail="Either text or a file must be provided.")

    content_to_summarize = ""
    if text:
        content_to_summarize = text
    elif file:
        if file.filename.endswith(".txt"):
            contents = await file.read()
            content_to_summarize = contents.decode("utf-8")
        elif file.filename.endswith(".pdf"):
            content_to_summarize = read_pdf(file.file)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload a .txt or .pdf file.")

    if not content_to_summarize.strip():
        raise HTTPException(status_code=400, detail="The provided text or file is empty.")

    summary = ""
    if model == "gemini":
        summary = get_gemini_summary(content_to_summarize)
    elif model == "groq":
        summary = get_groq_summary(content_to_summarize)
    else:
        raise HTTPException(status_code=400, detail="Invalid model selected. Choose 'gemini' or 'groq'.")

    return SummaryResponse(summary=summary)

@app.post("/compare/", response_model=ComparisonResponse)
async def compare(
    text: str = Form(None),
    file: UploadFile = File(None)
):
    try:
        if not text and not file:
            raise HTTPException(status_code=400, detail="Either text or a file must be provided.")

        content_to_summarize = ""
        if text:
            content_to_summarize = text
        elif file:
            if file.filename.endswith(".txt"):
                contents = await file.read()
                content_to_summarize = contents.decode("utf-8")
            elif file.filename.endswith(".pdf"):
                content_to_summarize = read_pdf(file.file)
            else:
                raise HTTPException(status_code=400, detail="Unsupported file type. Please upload a .txt or .pdf file.")

        if not content_to_summarize.strip():
            raise HTTPException(status_code=400, detail="The provided text or file is empty.")

        # Get summaries from both models with error handling
        try:
            print("Getting Groq summary...")
            groq_summary = get_groq_summary(content_to_summarize)
            print(f"Groq summary received: {len(groq_summary)} chars")
        except Exception as e:
            print(f"Groq error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")
        
        try:
            print("Getting Gemini summary...")
            gemini_summary = get_gemini_summary(content_to_summarize)
            print(f"Gemini summary received: {len(gemini_summary)} chars")
        except Exception as e:
            print(f"Gemini error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Gemini API error: {str(e)}")
        
        # Calculate similarity percentage
        try:
            print("Calculating similarity...")
            similarity = calculate_similarity(groq_summary, gemini_summary)
            print(f"Similarity calculated: {similarity}")
        except Exception as e:
            print(f"Similarity error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Similarity calculation error: {str(e)}")

        return ComparisonResponse(
            groq_summary=groq_summary,
            gemini_summary=gemini_summary,
            similarity_percentage=round(similarity, 2)
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error in compare: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
