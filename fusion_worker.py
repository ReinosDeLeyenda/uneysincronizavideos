import os
import numpy as np
import librosa
from scipy.io import wavfile

from ffmpeg_utils import inspeccionar_pistas, extraer_pista_wav, crear_mkv_dual_lossless_tramos
from fusion_sync import evaluar_capitulo_fusion
from idioma_utils import clasificar_pistas_archivo
from montaje_utils import ensamblar_tramos_en_buffer

def ejecutar_modo_fusion(
    ruta_en, rutas_fuentes, ruta_salida, fps_en, y_1080_en, dur_1080,
    sr_analisis, forzar_pal, ajuste_seg, usar_aux, etiqueta_p1, prioridad_pista1,
    codec_salida, modelo_idioma, temp_files, log_fn, on_exito
):
    if len(rutas_fuentes) != 2:
        raise RuntimeError("El modo Fusion 2->1 requiere exactamente 2 archivos en la lista.")

    log_fn("2/4 Analizando Capitulo 1 y Capitulo 2 para fusion...")
    caps_data = []
    for idx, ruta_f in enumerate(rutas_fuentes):
        nombre = os.path.basename(ruta_f)
        fps_f, _ = inspeccionar_pistas(ruta_f)
        aplicar_pal = forzar_pal or (fps_f is not None and fps_en is not None and abs(fps_f - 25.0) < 0.2 and (23.9 < fps_en < 24.1))
        log_fn(f"\nAnalizando Capitulo {idx+1}: {nombre} ({fps_f or '?'}fps)")
        p_spa_sel, y_spa, y_ref, tiene_en = clasificar_pistas_archivo(ruta_f, idx, sr_analisis, aplicar_pal, modelo_idioma, usar_aux, temp_files, log_fn)
        if p_spa_sel is None:
            raise RuntimeError(f"No se detecto audio en espanol en {nombre}.")
        caps_data.append({"nombre": nombre, "ruta_f": ruta_f, "p_spa": p_spa_sel, "y_spa": y_spa, "y_ref": y_ref, "tiene_en": tiene_en, "aplicar_pal": aplicar_pal})

    log_fn("\n3/4 Calculando puntos de sincronizacion y unificando capitulos...")
    tramos_c1 = evaluar_capitulo_fusion(y_1080_en, caps_data[0]["y_ref"], caps_data[0]["y_spa"], sr_analisis, ajuste_seg, "Capitulo 1", log_fn, es_cap2=False, tiene_ingles=caps_data[0]["tiene_en"])
    tramos_c2 = evaluar_capitulo_fusion(y_1080_en, caps_data[1]["y_ref"], caps_data[1]["y_spa"], sr_analisis, ajuste_seg, "Capitulo 2", log_fn, es_cap2=True, tiene_ingles=caps_data[1]["tiene_en"])

    sr_nativo = max(caps_data[0]["p_spa"]["sample_rate"], caps_data[1]["p_spa"]["sample_rate"])
    max_canales = max(caps_data[0]["p_spa"]["canales"], caps_data[1]["p_spa"]["canales"])
    es_stereo = max_canales > 1
    num_muestras = int(dur_1080 * sr_nativo)
    destino_nativo = np.zeros((max_canales, num_muestras), dtype=np.float32) if es_stereo else np.zeros(num_muestras, dtype=np.float32)

    for idx, (cap, tramos) in enumerate([(caps_data[0], tramos_c1), (caps_data[1], tramos_c2)]):
        wav_nat = f"_temp_nat_c{idx}.wav"
        temp_files.append(wav_nat)
        extraer_pista_wav(cap["ruta_f"], cap["p_spa"]["pos"], wav_nat, sr=sr_nativo, aplicar_pal_ntsc=cap["aplicar_pal"], mono=not es_stereo)
        y_nat, _ = librosa.load(wav_nat, sr=sr_nativo, mono=not es_stereo)
        if es_stereo and y_nat.ndim == 1:
            y_nat = np.tile(y_nat, (max_canales, 1))
        ensamblar_tramos_en_buffer(destino_nativo, y_nat, sr_nativo, tramos, es_cap1=(idx == 0))

    wav_final_lossless = "_temp_final_lossless.wav"
    temp_files.append(wav_final_lossless)
    datos_wav = np.int16(np.clip(destino_nativo.T if es_stereo else destino_nativo, -1.0, 1.0) * 32767)
    wavfile.write(wav_final_lossless, sr_nativo, datos_wav)

    log_fn(f"4/4 Creando MKV Dual Fusionado en {codec_salida} ({sr_nativo}Hz | Pista 1: {etiqueta_p1})...")
    crear_mkv_dual_lossless_tramos(ruta_en, wav_final_lossless, ruta_salida, prioridad_pista1=prioridad_pista1, codec_salida=codec_salida)
    log_fn("COMPLETADO CON EXITO!")
    if on_exito:
        on_exito(f"{os.path.basename(ruta_salida)}\n\nModo: Fusion 2->1 en {codec_salida} ({sr_nativo}Hz)")

