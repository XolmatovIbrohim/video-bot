"""
Bepul YouTube video bot - GITHUB ACTIONS versiyasi
Kalitlar kodda emas, GitHub "Secrets" dan olinadi.
"""

import PIL.Image
if not hasattr(PIL.Image, "ANTIALIAS"):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

import asyncio
import json
import os
import random
import shutil
import sys
import time

import edge_tts
import numpy as np
import requests
from moviepy.editor import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_videoclips,
    vfx,
)
from PIL import Image, ImageDraw, ImageFont

# Kalitlar GitHub Secrets dan keladi (kodga yozilmaydi!)
GEMINI_KEY = os.environ.get("GEMINI_KEY", "")
PIXABAY_KEY = os.environ.get("PIXABAY_KEY", "")

GEMINI_MODEL = "gemini-3.8-flash"
LANG = "o'zbek"
VOICE = "uz-UZ-SardorNeural"      # yoki uz-UZ-MadinaNeural
MODE = os.environ.get("MODE", "video")          # video / cartoon / photo
SHORTS = os.environ.get("SHORTS", "").strip().lower() in ("ha", "true", "1", "yes")
SUBTITLES = True
WORDS_PER_LINE = 5
OUT_DIR = "output"

WIDTH, HEIGHT = (720, 1280) if SHORTS else (1280, 720)
SCENE_COUNT = "4-5" if SHORTS else "6-8"


# ---------------- SSENARIY VA OVOZ ----------------

def make_script(topic: str) -> dict:
    prompt = (
        f"'{topic}' mavzusida qisqa YouTube video uchun ssenariy yoz. Til: {LANG}. "
        "Birinchi gap qiziqtiruvchi, hayratlanarli bo'lsin. "
        f"{SCENE_COUNT} ta sahna bo'lsin. Faqat JSON qaytar: "
        '{"title": "...", "description": "...", "tags": ["..."], '
        '"scenes": [{"narration": "diktor matni (2-3 gap)", '
        '"image_query": "stock video qidirish uchun 1-3 ta oddiy INGLIZCHA so\'z"}]}'
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_KEY}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    for urinish in range(4):
        try:
            r = requests.post(url, json=body, timeout=120)
            r.raise_for_status()
            break
        except requests.exceptions.RequestException as e:
            print(f"  Gemini xatosi ({urinish + 1}/4), qayta urinaman: {e}")
            time.sleep(5)
    else:
        raise RuntimeError("Gemini bilan aloqa o'rnatilmadi.")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


async def make_voice(text: str, path: str):
    await edge_tts.Communicate(text, VOICE).save(path)


# ---------------- PIXABAY ----------------

def download(url: str, path: str):
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                f.write(chunk)


def pixabay_video(query: str):
    r = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": PIXABAY_KEY, "q": query[:100], "per_page": 10, "safesearch": "true"},
        timeout=60,
    )
    r.raise_for_status()
    hits = r.json().get("hits", [])
    random.shuffle(hits)
    for h in hits:
        for size in ("small", "medium", "tiny"):
            u = h.get("videos", {}).get(size, {}).get("url")
            if u:
                return u
    return None


def pixabay_photo(query: str):
    r = requests.get(
        "https://pixabay.com/api/",
        params={
            "key": PIXABAY_KEY,
            "q": query[:100],
            "image_type": "illustration" if MODE == "cartoon" else "photo",
            "orientation": "vertical" if SHORTS else "horizontal",
            "per_page": 8,
            "safesearch": "true",
        },
        timeout=60,
    )
    r.raise_for_status()
    hits = r.json().get("hits", [])
    if not hits:
        return None
    return random.choice(hits)["largeImageURL"]


def make_image(query: str, topic: str, path: str):
    for q in (query, topic):
        for _ in range(2):
            try:
                url = pixabay_photo(q)
                if url:
                    download(url, path)
                    return
                break
            except Exception as e:
                print("  rasm xatosi, qayta urinaman:", e)
                time.sleep(2)
    Image.new("RGB", (WIDTH, HEIGHT), (30, 60, 120)).save(path)


# ---------------- SUBTITR ----------------

def get_font(size: int):
    for name in (
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def split_chunks(text: str, n: int):
    words = text.split()
    return [" ".join(words[i:i + n]) for i in range(0, len(words), n)] or [""]


def draw_subtitle(text: str) -> np.ndarray:
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    size = min(WIDTH, HEIGHT) // 13
    font = get_font(size)
    max_w = int(WIDTH * 0.88)

    lines, line = [], ""
    for w in text.split():
        test = (line + " " + w).strip()
        if draw.textlength(test, font=font) <= max_w:
            line = test
        else:
            if line:
                lines.append(line)
            line = w
    if line:
        lines.append(line)

    line_h = size * 1.25
    y = HEIGHT - line_h * len(lines) - HEIGHT * 0.08
    for ln in lines:
        x = (WIDTH - draw.textlength(ln, font=font)) / 2
        draw.text(
            (x, y), ln, font=font, fill=(255, 255, 255, 255),
            stroke_width=max(2, size // 14), stroke_fill=(0, 0, 0, 255),
        )
        y += line_h
    return np.array(img)


def subtitle_clips(narration: str, dur: float):
    chunks = split_chunks(narration, WORDS_PER_LINE)
    total_chars = max(1, sum(len(c) for c in chunks))
    clips, t = [], 0.0
    for c in chunks:
        d = dur * len(c) / total_chars
        rgba = draw_subtitle(c)
        rgb = ImageClip(np.ascontiguousarray(rgba[:, :, :3]))
        mask = ImageClip(rgba[:, :, 3] / 255.0, ismask=True)
        clips.append(rgb.set_mask(mask).set_start(t).set_duration(d))
        t += d
    return clips


# ---------------- FON ----------------

def fit_video(path: str, dur: float):
    clip = VideoFileClip(path).without_audio()
    scale = max(WIDTH / clip.w, HEIGHT / clip.h) * 1.01
    clip = clip.resize(scale)
    clip = clip.crop(x_center=clip.w / 2, y_center=clip.h / 2, width=WIDTH, height=HEIGHT)
    if clip.duration < dur:
        clip = clip.fx(vfx.loop, duration=dur)
    else:
        clip = clip.subclip(0, dur)
    return clip


def load_base(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    scale = max(WIDTH / img.width, HEIGHT / img.height)
    img = img.resize(
        (int(img.width * scale) + 1, int(img.height * scale) + 1), Image.LANCZOS
    )
    left = (img.width - WIDTH) // 2
    top = (img.height - HEIGHT) // 2
    return img.crop((left, top, left + WIDTH, top + HEIGHT))


def zoom_clip(img_path: str, dur: float):
    clip = ImageClip(np.array(load_base(img_path))).set_duration(dur)
    zoomed = clip.resize(lambda t: 1 + 0.08 * t / dur)
    return CompositeVideoClip(
        [zoomed.set_position("center")], size=(WIDTH, HEIGHT)
    ).set_duration(dur)


def get_background(query: str, topic: str, folder: str, i: int, dur: float):
    if MODE == "video":
        for q in (query, topic):
            try:
                url = pixabay_video(q)
                if url:
                    path = f"{folder}/s{i}.mp4"
                    download(url, path)
                    return fit_video(path, dur)
            except Exception as e:
                print("  video xatosi:", e)
        print("  lavha topilmadi, rasm ishlatiladi")
    img_path = f"{folder}/s{i}.jpg"
    make_image(query, topic, img_path)
    return zoom_clip(img_path, dur)


# ---------------- VIDEO ----------------

def build_video(script: dict, folder: str, topic: str) -> str:
    clips = []
    total = len(script["scenes"])
    for i, scene in enumerate(script["scenes"]):
        print(f"Sahna {i + 1}/{total}...", flush=True)
        audio_path = f"{folder}/s{i}.mp3"
        asyncio.run(make_voice(scene["narration"], audio_path))

        audio = AudioFileClip(audio_path)
        dur = audio.duration + 0.4
        bg = get_background(scene.get("image_query", topic), topic, folder, i, dur)

        layers = [bg]
        if SUBTITLES:
            layers += subtitle_clips(scene["narration"], dur)
        scene_clip = CompositeVideoClip(layers, size=(WIDTH, HEIGHT)).set_duration(dur)
        clips.append(scene_clip.set_audio(audio))

    final = concatenate_videoclips(clips, method="compose")
    out = f"{folder}/video.mp4"
    final.write_videofile(out, fps=24, codec="libx264", audio_codec="aac", logger=None)
    return out


def main():
    if not GEMINI_KEY or not PIXABAY_KEY:
        sys.exit("GEMINI_KEY yoki PIXABAY_KEY topilmadi. GitHub Secrets ni tekshiring!")
    topic = os.environ.get("TOPIC", "").strip() or input("Video mavzusi: ").strip()
    safe = "".join(ch if ch.isalnum() else "_" for ch in topic[:30]) or "video"
    folder = os.path.join(OUT_DIR, safe)
    os.makedirs(folder, exist_ok=True)

    script = make_script(topic)
    with open(f"{folder}/script.json", "w", encoding="utf-8") as f:
        json.dump(script, f, ensure_ascii=False, indent=2)
    print("Sarlavha:", script["title"], flush=True)

    video = build_video(script, folder, topic)

    os.makedirs("result", exist_ok=True)
    shutil.copy(video, "result/video.mp4")
    shutil.copy(f"{folder}/script.json", "result/script.json")
    print("Tayyor: result/video.mp4")


if __name__ == "__main__":
    main()
