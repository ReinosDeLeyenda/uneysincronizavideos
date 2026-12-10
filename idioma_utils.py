import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import subprocess
import json
import numpy as np
import librosa
from ffmpeg_utils import inspeccionar_pistas, extraer_pista_wav

def obtener_duracion_archivo(ruta, respaldo):
    try:
        cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", ruta]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return float(json.loads(res.stdout)["format"]["duration"])
    except Exception:
        return respaldo

def detectar_idioma_por_audio(modelo, y_audio, sr):
    """Escucha 5 tramos repartidos por todo el episodio y vota el idioma real."""
    duracion = len(y_audio) / sr
    if duracion < 20.0:
        return "desconocido", 0.0

    puntos = [0.15, 0.30, 0.50, 0.70, 0.85]
    votos = {}

    for pct in puntos:
        t_ini = pct * duracion
        if t_ini + 16.0 >= duracion:
            continue
        mejor_t = t_ini
        max_e = -1.0
        for sub_t in np.arange(t_ini, min(duracion - 16.0, t_ini + 45.0), 5.0):
            m = y_audio[int(sub_t * sr) : int((sub_t + 15.0) * sr)]
            e = float(np.mean(np.abs(m)))
            if e > max_e:
                max_e = e
                mejor_t = sub_t

        trozo = y_audio[int(mejor_t * sr) : int((mejor_t + 15.0) * sr)]
        if sr != 16000:
            trozo = librosa.resample(trozo, orig_sr=sr, target_sr=16000)

        res_lang = modelo.detect_language(trozo.astype(np.float32))
        lang = res_lang[0]
        prob = float(res_lang[1])
        votos[lang] = votos.get(lang, []) + [prob]

    if not votos:
        return "desconocido", 0.0

    mejor_lang = max(votos.keys(), key=lambda k: sum(votos[k]))
    prob_media = float(np.mean(votos[mejor_lang]))
    if len(votos[mejor_lang]) >= 3:
        prob_media = min(0.999, prob_media * 1.25)

    return mejor_lang, prob_media

def clasificar_pistas_archivo(ruta_f, idx, sr_analisis, aplicar_pal, modelo_idioma, usar_aux, temp_files, log_fn):
    _, pistas_audio = inspeccionar_pistas(ruta_f)
    if not pistas_audio:
        return None, None, None, False

    pistas_es = []
    pistas_en_aux = []

    for p in pistas_audio:
        pos = p["pos"]
        wav_p = f"_temp_f{idx}_p{pos}.wav"
        temp_files.append(wav_p)
        extraer_pista_wav(ruta_f, pos, wav_p, sr=sr_analisis, aplicar_pal_ntsc=aplicar_pal, mono=True)
        y_p, _ = librosa.load(wav_p, sr=sr_analisis)

        idioma, prob = detectar_idioma_por_audio(modelo_idioma, y_p, sr_analisis)
        log_fn(f"   Pista {p['desc']} -> Escuchado: [{idioma.upper()}] ({prob*100:.1f}%)")

        es_comentario = any(k in p["title"] for k in ["coment", "comment", "director"])
        if idioma == "es" and prob >= 0.70 and not es_comentario:
            pistas_es.append((prob, p, y_p))
        elif idioma == "en" and prob >= 0.70 and not es_comentario:
            pistas_en_aux.append((prob, p, y_p))

    if not pistas_es:
        return None, None, None, False

    pistas_es.sort(key=lambda x: x[0], reverse=True)
    _, p_spa_sel, y_spa = pistas_es[0]

    tiene_en = usar_aux and len(pistas_en_aux) > 0
    if tiene_en:
        pistas_en_aux.sort(key=lambda x: x[0], reverse=True)
        _, p_eng_sel, y_ref = pistas_en_aux[0]
        log_fn(f"   Seleccion: Espanol=#0:{p_spa_sel['pos']} | Ref. Ingles=#0:{p_eng_sel['pos']}")
    else:
        y_ref = y_spa
        log_fn(f"   Seleccion: Solo Espanol=#0:{p_spa_sel['pos']}")

    return p_spa_sel, y_spa, y_ref, tiene_en
