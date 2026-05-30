from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import google.generativeai as genai
import subprocess, json, os, re

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = None
video_data_store = {}
chat_history = []

class VideoRequest(BaseModel):
    url_a: str
    url_b: str

class ChatRequest(BaseModel):
    question: str

def extract_youtube_id(url):
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([^&?/]+)", url)
    return match.group(1) if match else None

def get_youtube_data(url):
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL")
    try:
        ytt = YouTubeTranscriptApi()
        fetched = ytt.fetch(video_id)
        transcript = " ".join([t.text for t in fetched])
    except Exception:
        transcript = "Transcript not available for this video."
    try:
        result = subprocess.run(
            ["yt-dlp", "--dump-json", "--no-download", "--no-warnings", url],
            capture_output=True, text=True, timeout=30
        )
        meta = json.loads(result.stdout)
    except Exception:
        meta = {}
    views = meta.get("view_count", 0) or 0
    likes = meta.get("like_count", 0) or 0
    comments = meta.get("comment_count", 0) or 0
    engagement = round((likes + comments) / views * 100, 2) if views > 0 else 0
    return {
        "transcript": transcript,
        "creator": meta.get("uploader", "Unknown"),
        "views": views, "likes": likes, "comments": comments,
        "duration": meta.get("duration_string", "N/A"),
        "upload_date": meta.get("upload_date", "N/A"),
        "hashtags": meta.get("tags", [])[:5],
        "followers": meta.get("channel_follower_count", 0) or 0,
        "engagement_rate": engagement, "platform": "YouTube"
    }

def get_instagram_data(url):
    try:
        result = subprocess.run(
            ["yt-dlp", "--dump-json", "--no-download", "--no-warnings", url],
            capture_output=True, text=True, timeout=30
        )
        meta = json.loads(result.stdout)
    except Exception:
        meta = {}
    views = meta.get("view_count", 0) or 0
    likes = meta.get("like_count", 0) or 0
    comments = meta.get("comment_count", 0) or 0
    engagement = round((likes + comments) / views * 100, 2) if views > 0 else 0
    return {
        "transcript": meta.get("description", "No description available."),
        "creator": meta.get("uploader", "Unknown"),
        "views": views, "likes": likes, "comments": comments,
        "duration": meta.get("duration_string", "N/A"),
        "upload_date": meta.get("upload_date", "N/A"),
        "hashtags": meta.get("tags", [])[:5],
        "followers": meta.get("channel_follower_count", 0) or 0,
        "engagement_rate": engagement, "platform": "Instagram"
    }

@app.post("/analyze")
async def analyze_videos(req: VideoRequest):
    global vectorstore, chat_history
    chat_history = []
    try:
        video_a = get_youtube_data(req.url_a)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"YouTube error: {str(e)}")
    try:
        video_b = get_instagram_data(req.url_b)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Instagram error: {str(e)}")
    video_data_store["A"] = video_a
    video_data_store["B"] = video_b
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks_a = splitter.split_text(video_a["transcript"])
    chunks_b = splitter.split_text(video_b["transcript"])
    if not chunks_a: chunks_a = [video_a["transcript"]]
    if not chunks_b: chunks_b = [video_b["transcript"]]
    all_texts = chunks_a + chunks_b
    all_meta = [{"video_id": "A"}] * len(chunks_a) + [{"video_id": "B"}] * len(chunks_b)
    vectorstore = Chroma.from_texts(all_texts, embeddings, metadatas=all_meta)
    return {"video_a": video_a, "video_b": video_b, "status": "ready"}

@app.post("/chat")
async def chat(req: ChatRequest):
    global vectorstore, chat_history
    if not vectorstore:
        raise HTTPException(status_code=400, detail="Analyze videos first")
    docs = vectorstore.similarity_search(req.question, k=4)
    context = "\n\n".join([f"[Video {d.metadata['video_id']}]: {d.page_content}" for d in docs])
    sources = list(set([f"Video {d.metadata['video_id']}" for d in docs]))
    history_text = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history[-6:]])
    prompt = f"""You are VideoIQ AI, an expert video content analyst.

Video A Metadata: {json.dumps(video_data_store.get('A', {}))}
Video B Metadata: {json.dumps(video_data_store.get('B', {}))}

Relevant transcript chunks:
{context}

Conversation history:
{history_text}

Question: {req.question}

Answer with specific data, cite which video and chunk you are referencing."""

    model = genai.GenerativeModel("gemini-2.0-flash")

    def stream():
        try:
            response = model.generate_content(prompt, stream=True)
            full = ""
            for chunk in response:
                if chunk.text:
                    full += chunk.text
                    yield chunk.text
            chat_history.append({"role": "user", "content": req.question})
            chat_history.append({"role": "assistant", "content": full})
        except Exception as e:
            yield f"Error: {str(e)}"

    return StreamingResponse(stream(), media_type="text/plain",
                             headers={"X-Sources": json.dumps(sources)})

@app.get("/")
async def root():
    return {"message": "VideoIQ AI Backend Running!"}