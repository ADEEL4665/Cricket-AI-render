import gradio as gr
import sqlite3, secrets, os
from main import db, hash_pw, FEEDBACK, analyzer

def _extract_path(video_file):
    if video_file is None:
        return None
    if isinstance(video_file, list):
        if len(video_file) == 0:
            return None
        video_file = video_file[0]
    if isinstance(video_file, dict):
        return video_file.get("path") or video_file.get("name")
    if hasattr(video_file, "path") and video_file.path:
        return video_file.path
    if hasattr(video_file, "name") and video_file.name:
        return video_file.name
    return str(video_file)

def api_register(name: str, email: str, password: str):
    if len(password) < 6:
        return {"error": "Password must be at least 6 characters"}
    salt = secrets.token_hex(8)
    token = secrets.token_hex(16)
    try:
        db.execute(
            "INSERT INTO users (name,email,salt,pw_hash,token) VALUES (?,?,?,?,?)",
            (name, email.lower(), salt, hash_pw(password, salt), token))
        db.commit()
    except sqlite3.IntegrityError:
        return {"error": "Email already registered"}
    return {"name": name, "email": email.lower(), "token": token}

def api_login(email: str, password: str):
    row = db.execute(
        "SELECT name,salt,pw_hash,token FROM users WHERE email=?",
        (email.lower(),)).fetchone()
    if not row or hash_pw(password, row[1]) != row[2]:
        return {"error": "Wrong email or password"}
    return {"name": row[0], "email": email.lower(), "token": row[3]}

def api_analyze(video_file, token: str = ""):
    video_path = _extract_path(video_file)
    if not video_path or not os.path.exists(video_path):
        return {"error": "No valid video file received"}
    size_mb = round(os.path.getsize(video_path) / 1024 / 1024, 2)
    res = analyzer.analyze(video_path)
    if res.get("status") != "ok":
        return {
            "error": res.get("message", "Could not detect a valid cricket shot"),
            "reason": res.get("reason"),
            "details": res
        }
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

with gr.Blocks() as demo:
    gr.Markdown("# CricketAI Coach API is Live!")
    with gr.Tab("Analyze Shot"):
        vid = gr.File(label="Upload Cricket Shot Video (.mp4)", file_types=["video"])
        tok = gr.Textbox(label="Auth Token (Optional)")
        out_a = gr.JSON(label="Analysis Result")
        gr.Button("Analyze").click(api_analyze, [vid, tok], out_a, api_name="analyze")
    with gr.Tab("Register"):
        r_name = gr.Textbox(label="Name")
        r_email = gr.Textbox(label="Email")
        r_pass = gr.Textbox(label="Password", type="password")
        out_r = gr.JSON(label="Register Result")
        gr.Button("Register").click(api_register, [r_name, r_email, r_pass], out_r, api_name="register")
    with gr.Tab("Login"):
        l_email = gr.Textbox(label="Email")
        l_pass = gr.Textbox(label="Password", type="password")
        out_l = gr.JSON(label="Login Result")
        gr.Button("Login").click(api_login, [l_email, l_pass], out_l, api_name="login")

demo.queue()
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))