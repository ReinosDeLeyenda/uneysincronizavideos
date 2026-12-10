import subprocess
import json
import os

def a_relativa(ruta):
    try:
        return os.path.relpath(ruta)
    except ValueError:
        return ruta

def inspeccionar_pistas(ruta):
    fps = None
    pistas_audio = []
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=index,codec_type,codec_name,channels,sample_rate,bit_rate,r_frame_rate:stream_tags=language,title",
            "-of", "json", ruta
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        data = json.loads(res.stdout)
        for s in data.get("streams", []):
            if s.get("codec_type") == "video" and fps is None:
                rate = s.get("r_frame_rate", "0/1")
                num, den = map(int, rate.split("/"))
                if den > 0 and num > 0:
                    fps = round(num / den, 3)
            elif s.get("codec_type") == "audio":
                pos = len(pistas_audio)
                tags = s.get("tags", {})
                lang = tags.get("language", "").lower()
                title = tags.get("title", "").lower()
                codec = s.get("codec_name", "")
                canales = int(s.get("channels", 2))
                sr_orig = int(s.get("sample_rate", 48000))
                pistas_audio.append({
                    "pos": pos, "lang": lang, "title": title, "codec": codec,
                    "canales": canales, "sample_rate": sr_orig,
                    "desc": f"#0:{pos}[{codec}|{canales}ch|{sr_orig}Hz|{lang or '?'}|{title or 'sin titulo'}]"
                })
    except Exception:
        pass
    return fps, pistas_audio

def ejecutar_ffmpeg(cmd):
    resultado = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if resultado.returncode != 0:
        detalle = resultado.stderr.strip().splitlines()[-1] if resultado.stderr.strip() else f"Codigo {resultado.returncode}"
        raise RuntimeError(f"Fallo en FFmpeg: {detalle}")

def extraer_pista_wav(ruta_video, indice_audio, ruta_wav, sr=22050, aplicar_pal_ntsc=False, mono=True):
    cmd = ["ffmpeg", "-y", "-i", ruta_video, "-map", f"0:a:{indice_audio}", "-vn"]
    if mono:
        cmd.extend(["-ac", "1"])
    cmd.extend(["-ar", str(sr)])
    if aplicar_pal_ntsc:
        cmd.extend(["-af", "atempo=0.95904"])
    cmd.extend(["-loglevel", "error", ruta_wav])
    ejecutar_ffmpeg(cmd)

def _args_codec(codec_eleccion):
    if codec_eleccion == "AC3 640k":
        return ["ac3", "-b:a", "640k"], "AC3 640k"
    elif codec_eleccion == "AC3 448k":
        return ["ac3", "-b:a", "448k"], "AC3 448k"
    elif codec_eleccion == "EAC3 640k":
        return ["eac3", "-b:a", "640k"], "EAC3 640k"
    elif codec_eleccion == "AAC 320k":
        return ["aac", "-b:a", "320k"], "AAC 320k"
    return ["flac"], "FLAC Lossless"

def crear_mkv_dual_directo(ruta_video_en, ruta_fuente_spa, idx_pista_spa, offset_seg, ruta_salida, prioridad_pista1="spa"):
    if prioridad_pista1 == "eng":
        map_audio = [
            "-map", "0:a:0", "-map", f"1:a:{idx_pista_spa}",
            "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=Ingles", "-disposition:a:0", "default",
            "-metadata:s:a:1", "language=spa", "-metadata:s:a:1", "title=Espanol", "-disposition:a:1", "0",
        ]
    else:
        map_audio = [
            "-map", f"1:a:{idx_pista_spa}", "-map", "0:a:0",
            "-metadata:s:a:0", "language=spa", "-metadata:s:a:0", "title=Espanol", "-disposition:a:0", "default",
            "-metadata:s:a:1", "language=eng", "-metadata:s:a:1", "title=Ingles", "-disposition:a:1", "0",
        ]

    cmd = [
        "ffmpeg", "-y", "-i", ruta_video_en, "-itsoffset", f"{offset_seg:.4f}", "-i", ruta_fuente_spa,
        "-map", "0:v:0", *map_audio, "-c:v", "copy", "-c:a", "copy", "-loglevel", "error", ruta_salida
    ]
    ejecutar_ffmpeg(cmd)

def crear_mkv_dual_lossless_tramos(ruta_video_en, ruta_wav_spa_48k, ruta_salida, prioridad_pista1="spa", codec_salida="FLAC Lossless"):
    c_args, c_label = _args_codec(codec_salida)
    if prioridad_pista1 == "eng":
        map_audio = [
            "-map", "0:a:0", "-map", "1:a:0",
            "-c:a:0", "copy", "-c:a:1", *c_args,
            "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=Ingles", "-disposition:a:0", "default",
            "-metadata:s:a:1", "language=spa", "-metadata:s:a:1", f"title=Espanol ({c_label})", "-disposition:a:1", "0",
        ]
    else:
        map_audio = [
            "-map", "1:a:0", "-map", "0:a:0",
            "-c:a:0", *c_args, "-c:a:1", "copy",
            "-metadata:s:a:0", "language=spa", "-metadata:s:a:0", f"title=Espanol ({c_label})", "-disposition:a:0", "default",
            "-metadata:s:a:1", "language=eng", "-metadata:s:a:1", "title=Ingles", "-disposition:a:1", "0",
        ]

    cmd = ["ffmpeg", "-y", "-i", ruta_video_en, "-i", ruta_wav_spa_48k, "-map", "0:v:0", *map_audio, "-c:v", "copy", "-loglevel", "error", ruta_salida]
    ejecutar_ffmpeg(cmd)
