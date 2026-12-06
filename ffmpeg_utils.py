import subprocess
import json
import os

def a_relativa(ruta):
    try:
        return os.path.relpath(ruta)
    except ValueError:
        return ruta

def inspeccionar_pistas(ruta):
    """Detecta FPS y los índices exactos de pista en español y pista en inglés."""
    fps = None
    idx_spa = 0
    idx_eng = None
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=index,codec_type,r_frame_rate:stream_tags=language,title",
            "-of", "json", ruta
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        data = json.loads(res.stdout)
        audios = []
        for s in data.get("streams", []):
            if s.get("codec_type") == "video" and fps is None:
                rate = s.get("r_frame_rate", "0/1")
                num, den = map(int, rate.split("/"))
                if den > 0 and num > 0:
                    fps = round(num / den, 3)
            elif s.get("codec_type") == "audio":
                tags = s.get("tags", {})
                lang = (tags.get("language", "") + " " + tags.get("title", "")).lower()
                audios.append((len(audios), lang))

        for pos, lang in audios:
            if any(k in lang for k in ["spa", "esp", "castellano", "spanish"]):
                idx_spa = pos
            elif any(k in lang for k in ["eng", "ing", "english", "original"]):
                idx_eng = pos

        if idx_eng is None and len(audios) > 1:
            idx_eng = 1 if idx_spa == 0 else 0
    except Exception:
        pass
    return fps, idx_spa, idx_eng

def ejecutar_ffmpeg(cmd):
    resultado = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace"
    )
    if resultado.returncode != 0:
        detalle = resultado.stderr.strip().splitlines()[-1] if resultado.stderr.strip() else f"Código {resultado.returncode}"
        raise RuntimeError(f"Fallo en FFmpeg: {detalle}")

def extraer_pista_wav(ruta_video, indice_audio, ruta_wav, sr=22050, aplicar_pal_ntsc=False):
    cmd = ["ffmpeg", "-y", "-i", ruta_video, "-map", f"0:a:{indice_audio}", "-vn", "-ac", "1", "-ar", str(sr)]
    if aplicar_pal_ntsc:
        cmd.extend(["-af", "atempo=0.95904"])
    cmd.extend(["-loglevel", "error", ruta_wav])
    ejecutar_ffmpeg(cmd)

def crear_mkv_dual(ruta_video_en, ruta_wav_spa, ruta_salida):
    cmd = [
        "ffmpeg", "-y",
        "-i", ruta_video_en,
        "-i", ruta_wav_spa,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-map", "0:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-metadata:s:a:0", "language=spa",
        "-metadata:s:a:0", "title=Español",
        "-metadata:s:a:1", "language=eng",
        "-metadata:s:a:1", "title=Inglés",
        "-loglevel", "error",
        ruta_salida
    ]
    ejecutar_ffmpeg(cmd)
