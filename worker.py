import os
import numpy as np
import librosa
from scipy.io import wavfile

from ffmpeg_utils import inspeccionar_pistas, extraer_pista_wav, crear_mkv_dual
from audio_sync import sincronizar_capitulo
from visualizador import generar_imagen_ondas

def ejecutar_proceso_completo(config, log_fn, on_exito, on_error, on_fin):
    sr = 22050
    temp_files = [
        "_temp_1080_en.wav", "_temp_c1_spa.wav", "_temp_c1_en.wav",
        "_temp_c2_spa.wav", "_temp_c2_en.wav", "_temp_pares.wav", "_temp_final.wav"
    ]

    ruta_en = config["ruta_en"]
    ruta_es1 = config["ruta_es1"]
    ruta_es2 = config["ruta_es2"]
    ruta_pares = config.get("ruta_pares", "").strip()
    ruta_salida = config["ruta_salida"]
    pal_ntsc = config["pal_ntsc"]
    umbral_db = config["umbral_db"]
    ajuste_seg = config["ajuste_ms"] / 1000.0
    usar_aux = config["usar_aux"]

    try:
        _, _, _ = inspeccionar_pistas(ruta_en)
        _, idx_c1_spa, idx_c1_en = inspeccionar_pistas(ruta_es1)
        _, idx_c2_spa, idx_c2_en = inspeccionar_pistas(ruta_es2)

        tiene_en_c1 = usar_aux and (idx_c1_en is not None)
        tiene_en_c2 = usar_aux and (idx_c2_en is not None)
        tiene_pares = bool(ruta_pares and os.path.exists(ruta_pares))

        log_fn(f"Pistas Cap.1 -> Español: #0:{idx_c1_spa} | Inglés Ref: {'#0:'+str(idx_c1_en) if tiene_en_c1 else 'No disponible'}")
        log_fn(f"Pistas Cap.2 -> Español: #0:{idx_c2_spa} | Inglés Ref: {'#0:'+str(idx_c2_en) if tiene_en_c2 else 'No disponible'}")

        log_fn("1/4 Extrayendo pistas de audio...")
        extraer_pista_wav(ruta_en, 0, temp_files[0], sr=sr, aplicar_pal_ntsc=False)
        extraer_pista_wav(ruta_es1, idx_c1_spa, temp_files[1], sr=sr, aplicar_pal_ntsc=pal_ntsc)
        if tiene_en_c1:
            extraer_pista_wav(ruta_es1, idx_c1_en, temp_files[2], sr=sr, aplicar_pal_ntsc=pal_ntsc)

        extraer_pista_wav(ruta_es2, idx_c2_spa, temp_files[3], sr=sr, aplicar_pal_ntsc=pal_ntsc)
        if tiene_en_c2:
            extraer_pista_wav(ruta_es2, idx_c2_en, temp_files[4], sr=sr, aplicar_pal_ntsc=pal_ntsc)

        if tiene_pares:
            _, idx_pares_spa, _ = inspeccionar_pistas(ruta_pares)
            log_fn(f"Extrayendo pista de comparación 'Pares' (#0:{idx_pares_spa})...")
            extraer_pista_wav(ruta_pares, idx_pares_spa, temp_files[5], sr=sr, aplicar_pal_ntsc=False)

        log_fn("2/4 Cargando formas de onda en memoria...")
        y_1080_en, _ = librosa.load(temp_files[0], sr=sr)
        y_c1_spa, _ = librosa.load(temp_files[1], sr=sr)
        y_c1_ref, _ = librosa.load(temp_files[2], sr=sr) if tiene_en_c1 else (y_c1_spa, sr)

        y_c2_spa, _ = librosa.load(temp_files[3], sr=sr)
        y_c2_ref, _ = librosa.load(temp_files[4], sr=sr) if tiene_en_c2 else (y_c2_spa, sr)

        y_pares, _ = librosa.load(temp_files[5], sr=sr) if tiene_pares else (None, sr)

        dur_total_en = len(y_1080_en) / sr

        log_fn("3/4 Sincronizando actos por correlación exacta...")
        pista1 = sincronizar_capitulo(
            y_1080_en, y_c1_ref, y_c1_spa, sr, umbral_db,
            0.0, (dur_total_en / 2.0) + 120.0, ajuste_seg, "Capítulo 1", log_fn, es_cap2=False, tiene_ingles=tiene_en_c1
        )
        pista2 = sincronizar_capitulo(
            y_1080_en, y_c2_ref, y_c2_spa, sr, umbral_db,
            (dur_total_en / 2.0) - 240.0, dur_total_en, ajuste_seg, "Capítulo 2", log_fn, es_cap2=True, tiene_ingles=tiene_en_c2
        )

        mascara_p2 = np.abs(pista2) > 1e-4
        pista_final = np.where(mascara_p2, pista2, pista1)

        if np.max(np.abs(pista_final)) < 1e-4:
            raise RuntimeError("La pista resultante quedó vacía.")

        log_fn("Generando imagen comparativa con marcas de minutos (comparativa_ondas.png)...")
        generar_imagen_ondas(
            y_1080_en,
            y_c1_spa, y_c1_ref if tiene_en_c1 else None,
            y_c2_spa, y_c2_ref if tiene_en_c2 else None,
            pista_final, sr, y_pares=y_pares, ruta_imagen="comparativa_ondas.png"
        )

        wavfile.write(temp_files[6], sr, np.int16(np.clip(pista_final, -1.0, 1.0) * 32767))

        log_fn("4/4 Creando archivo MKV 1080p Dual...")
        crear_mkv_dual(ruta_en, temp_files[6], ruta_salida)

        log_fn("¡COMPLETADO CON ÉXITO!")
        on_exito(os.path.basename(ruta_salida))

    except Exception as e:
        msg_error = str(e)
        log_fn(f"ERROR: {msg_error}")
        on_error(msg_error)

    finally:
        for f in temp_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
        on_fin()
