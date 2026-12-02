import sqlite3, hashlib, secrets, os, shutil
from fastapi import FastAPI, HTTPException, UploadFile, File, Header
from pydantic import BaseModel
from shot_inference import ShotAnalyzer

app = FastAPI()

# Model ko ek baar load karein (current folder '.' se)
analyzer = ShotAnalyzer(".")

db = sqlite3.connect("users.db", check_same_thread=False)
db.execute("""CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, email TEXT UNIQUE,
    salt TEXT, pw_hash TEXT, token TEXT)""")
db.commit()

class RegisterIn(BaseModel):
    name: str
    email: str
    password: str

class LoginIn(BaseModel):
    email: str
    password: str

def hash_pw(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 100000).hex()

@app.post("/register")
def register(d: RegisterIn):
    if len(d.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")
    salt = secrets.token_hex(8)
    token = secrets.token_hex(16)
    try:
        db.execute(
            "INSERT INTO users (name,email,salt,pw_hash,token) VALUES (?,?,?,?,?)",
            (d.name, d.email.lower(), salt, hash_pw(d.password, salt), token))
        db.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(400, "Email already registered")
    return {"name": d.name, "email": d.email.lower(), "token": token}

@app.post("/login")
def login(d: LoginIn):
    row = db.execute(
        "SELECT name,salt,pw_hash,token FROM users WHERE email=?",
        (d.email.lower(),)).fetchone()
    if not row or hash_pw(d.password, row[1]) != row[2]:
        raise HTTPException(401, "Wrong email or password")
    return {"name": row[0], "email": d.email.lower(), "token": row[3]}

FEEDBACK = {
    "drive": "Good balance. Keep your head over the ball and extend your front arm through the shot.",
    "pull": "Rock back and turn your shoulders early. Keep your eyes level as you swivel.",
    "cut": "Wait for the ball to come close, then hit it with a firm wrist and a high elbow.",
    "sweep": "Get low with your front knee down and roll your wrists over to keep the ball down.",
    "flick": "Use your wrists on the leg side and keep your front elbow pointing at the bowler.",
    "slog": "Keep a stable base, watch the ball onto the bat, and swing cleanly through the line.",
    "misc": "Shot detected, but technique looks unorthodox. Focus on footwork and head position."
}

@app.post("/analyze")
async def analyze(video: UploadFile = File(...),
                  authorization: str = Header(None)):
    # Agar 'Bearer ' laga ho to usay saaf karein, aur local testing mein 401 block na karein
    clean_token = authorization.replace("Bearer ", "").strip() if authorization else ""
    if clean_token:
        db.execute("SELECT id FROM users WHERE token=?", (clean_token,)).fetchone()
    
    temp_path = f"temp_{secrets.token_hex(4)}_{video.filename}"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        
        size_mb = round(os.path.getsize(temp_path) / 1024 / 1024, 2)
        res = analyzer.analyze(temp_path)
        
        if res.get("status") != "ok":
            raise HTTPException(400, res.get("message", "Could not detect a valid cricket shot"))
            
        raw_shot = str(res.get("shot", "misc")).lower()
        conf_val = res.get("confidence", 0.85)
        conf_pct = int(round(conf_val * 100)) if conf_val <= 1.0 else int(round(conf_val))
        feedback_text = res.get("feedback") or FEEDBACK.get(raw_shot, "Good effort! Keep practicing your stance and timing.")
        
        return {
            "shot": raw_shot.title(),
            "confidence": conf_pct,
            "feedback": feedback_text,
            "size_mb": size_mb,
            "demo": False,
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)