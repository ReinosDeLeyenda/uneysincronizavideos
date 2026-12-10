import subprocess
import json
import re
import numpy as np
import librosa
from difflib import SequenceMatcher

def _tiempo_a_seg(t_str):
    h, m, s_ms = t_str.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s_ms)

def _parsear_srt(texto_srt):
    bloques = re.split(r'\r?\n\r?\n', texto_srt.strip())
    segs = []
    for b in bloques:
        lineas = [l.strip() for l in b.splitlines() if l.strip()]
        for i, l in enumerate(lineas):
            m = re.match(r'(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})', l)
            if m:
                ini = _tiempo_a_seg(m.group(1))
                fin = _tiempo_a_seg(m.group(2))
                txt = " ".join(lineas[i+1:])
                txt = re.sub(r'<[^>]+>|\{[^}]+\}', '', txt).strip()
                if txt:
                    segs.append((ini, fin, txt))
                break
    return segs

def _limpiar_texto(t):
    t = t.lower()
    t = re.sub(r'[¿\?¡!,\.;:\-\"\'\(\)]', '', t)
    for a, b in [('á','a'),('é','e'),('í','i'),('ó','o'),('ú','u'),('ü','u')]:
        t = t.replace(a, b)
    return re.sub(r'\s+', ' ', t).strip()

def extraer_subtitulos_espanol_1080p(ruta_1080, log_fn):
    """Busca y extrae la pista de subtitulos en espanol del MKV 1080p."""
    try:
        cmd = ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=index,codec_name:stream_tags=language,title", "-of", "json", ruta_1080]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        subs = json.loads(res.stdout).get("streams", [])
        idx_spa = None
        idx_fallback = None
        for pos, s in enumerate(subs):
            codec = s.get("codec_name", "").lower()
            if codec in ["subrip", "srt", "ass", "ssa", "mov_text", "webvtt"]:
                lang = s.get("tags", {}).get("language", "").lower()
                title = s.get("tags", {}).get("title", "").lower()
                if any(k in (lang + " " + title) for k in ["spa", "esp", "es", "castellano", "spanish", "latino"]):
                    idx_spa = pos
                    break
                if idx_fallback is None:
                    idx_fallback = pos

        elegido = idx_spa if idx_spa is not None else idx_fallback
        if elegido is not None:
            cmd_ext = ["ffmpeg", "-y", "-i", ruta_1080, "-map", f"0:s:{elegido}", "-f", "srt", "-loglevel", "error", "pipe:1"]
            res_srt = subprocess.run(cmd_ext, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
            segs = _parsear_srt(res_srt.stdout)
            if len(segs) >= 20:
                log_fn(f"   [Master 1080p] Subtitulos en espanol extraidos (#0:s:{elegido} -> {len(segs)} lineas).")
                return segs
    except Exception as e:
        log_fn(f"   [Master 1080p] Aviso al leer subtitulos: {e}")
    return None

def calcular_anclas_subtitulos_spa(segs_sub_1080, y_spa, sr, modelo_whisper, ajuste_seg, nombre_fuente, log_fn):
    """Transcribe el audio castellano y empareja cada frase contra los subtitulos en espanol del 1080p."""
    y_16k = librosa.resample(y_spa, orig_sr=sr, target_sr=16000) if sr != 16000 else y_spa
    segmentos, _ = modelo_whisper.transcribe(y_16k.astype(np.float32), language="es", beam_size=1, vad_filter=True)
    segs_audio = [(float(s.start), float(s.end), s.text.strip()) for s in segmentos if s.text.strip()]

    if len(segs_audio) < 15 or len(segs_sub_1080) < 15:
        return None, None, 0.0

    subs_limpios = [(ini, fin, _limpiar_texto(txt)) for ini, fin, txt in segs_sub_1080 if len(_limpiar_texto(txt)) >= 10]
    anclas = []

    for ini_au, fin_au, txt_au in segs_audio:
        t_au_clean = _limpiar_texto(txt_au)
        if len(t_au_clean) < 12:
            continue

        mejor_sim = 0.0
        mejor_offset = None

        for ini_sub, fin_sub, t_sub_clean in subs_limpios:
            diff_t = ini_sub - ini_au
            if abs(diff_t) > 90.0:
                continue
            sim = SequenceMatcher(None, t_au_clean, t_sub_clean).ratio()
            if sim > mejor_sim:
                mejor_sim = sim
                mejor_offset = diff_t + ajuste_seg

        # Solo aceptar coincidencias textuales claras (> 62% de similitud de palabras)
        if mejor_offset is not None and mejor_sim >= 0.62:
            anclas.append((ini_au, mejor_offset, mejor_sim))

    if len(anclas) < 10:
        log_fn(f"   [{nombre_fuente}] Pocas coincidencias textuales con subtitulos ({len(anclas)}). Usando respaldo por onda...")
        return None, None, 0.0

    tiempos = np.array([a[0] for a in anclas])
    offsets = np.array([a[1] for a in anclas])
    confs = np.array([a[2] for a in anclas])
    log_fn(f"   [{nombre_fuente}] Sincronizado por subtitulos SPA: {len(anclas)} frases clavadas (Similitud media: {np.mean(confs)*100:.1f}%).")
    return tiempos, offsets, float(np.mean(confs))
