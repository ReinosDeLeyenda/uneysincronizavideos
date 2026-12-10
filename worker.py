import os
import numpy as np
import librosa
from scipy.io import wavfile
from faster_whisper import WhisperModel

from ffmpeg_utils import inspeccionar_pistas, extraer_pista_wav, crear_mkv_dual_directo, crear_mkv_dual_lossless_tramos
from audio_sync import evaluar_sincronizacion_sin_perdida
from visualizador import generar_imagen_ondas
from idioma_utils import obtener_duracion_archivo, clasificar_pistas_archivo
from montaje_utils import ensamblar_tramos_en_buffer, generar_vista_previa_rapida
from fusion_worker import ejecutar_modo_fusion

def ejecutar_previsualizacion_previa(config, log_fn, on_exito, on_error, on_fin):
    generar_vista_previa_rapida(config, log_fn, on_exito, on_error, on_fin)

def procesar_un_episodio(config, log_fn, modelo_idioma=None):
    sr_analisis = 22050
    temp_files = []
    modo = config.get("modo", "competitivo")
    ruta_en = config["ruta_en"]
    rutas_fuentes = config["rutas_fuentes"]
    ruta_salida = config["ruta_salida"]
    forzar_pal = config["pal_ntsc"]
    ajuste_seg = config["ajuste_ms"] / 1000.0
    usar_aux = config["usar_aux"]
    prioridad_pista1 = config.get("prioridad_pista1", "spa")
    codec_salida = config.get("codec_salida", "FLAC Lossless")
    forzar_recod = config.get("forzar_recodificar", False)

    try:
        if modelo_idioma is None:
            log_fn("Cargando modelo neuronal ligero de identificacion de idioma (tiny)...")
            modelo_idioma = WhisperModel("tiny", device="cpu", compute_type="int8")

        fps_en, pistas_en = inspeccionar_pistas(ruta_en)
        desc_en = " ".join(p["desc"] for p in pistas_en) if pistas_en else "sin info"
        log_fn(f"1/4 Extrayendo referencia 1080p ({fps_en or '?'} fps | {desc_en})...")
        wav_1080 = "_temp_1080_en.wav"
        temp_files.append(wav_1080)
        extraer_pista_wav(ruta_en, 0, wav_1080, sr=sr_analisis, aplicar_pal_ntsc=False, mono=True)
        y_1080_en, _ = librosa.load(wav_1080, sr=sr_analisis)
        dur_1080 = len(y_1080_en) / sr_analisis
        etiqueta_p1 = "Ingles" if prioridad_pista1 == "eng" else "Espanol"

        if modo == "fusion":
            ejecutar_modo_fusion(
                ruta_en, rutas_fuentes, ruta_salida, fps_en, y_1080_en, dur_1080,
                sr_analisis, forzar_pal, ajuste_seg, usar_aux, etiqueta_p1, prioridad_pista1,
                codec_salida, modelo_idioma, temp_files, log_fn, None
            )
            return True, f"Fusion 2->1 ({codec_salida})"

        candidatos = []
        log_fn(f"2/4 Evaluando {len(rutas_fuentes)} fuentes candidatas...")
        for idx, ruta_f in enumerate(rutas_fuentes):
            nombre = os.path.basename(ruta_f)
            fps_f, _ = inspeccionar_pistas(ruta_f)
            dur_f_real = obtener_duracion_archivo(ruta_f, dur_1080)
            ratio_dur = dur_f_real / max(1.0, dur_1080)
            es_pal_real = (fps_f is not None and fps_en is not None and abs(fps_f - 25.0) < 0.2 and (23.9 < fps_en < 24.1) and (0.945 <= ratio_dur <= 0.970))
            aplicar_pal = forzar_pal or es_pal_real

            info_fps = f"{fps_f}fps -> NTSC" if aplicar_pal else f"{fps_f or '?'}fps"
            log_fn(f"\nAnalizando [{idx+1}/{len(rutas_fuentes)}] {nombre} ({info_fps})")

            p_spa_sel, y_spa, y_ref, tiene_en = clasificar_pistas_archivo(ruta_f, idx, sr_analisis, aplicar_pal, modelo_idioma, usar_aux, temp_files, log_fn)
            if p_spa_sel is None:
                log_fn("   [!] Descartada: Sin pista en espanol valida.")
                continue

            res_sync = evaluar_sincronizacion_sin_perdida(y_1080_en, y_ref, y_spa, sr_analisis, ajuste_seg, nombre, log_fn, tiene_ingles=tiene_en)
            if res_sync is not None and res_sync["score"] > 0:
                if res_sync["score"] < 0.22:
                    log_fn(f"   [!] RECHAZADO (Posible capitulo distinto): Score {res_sync['score']:.3f}")
                    continue
                if aplicar_pal or forzar_recod:
                    res_sync["es_lineal"] = False
                candidatos.append({"nombre": nombre, "ruta_f": ruta_f, "p_spa_info": p_spa_sel, "aplicar_pal": aplicar_pal, "y_spa_orig": y_spa, "tiene_en": tiene_en, **res_sync})

        if not candidatos:
            raise RuntimeError("Ninguna de las fuentes logro sincronizarse con el video 1080p.")

        candidatos.sort(key=lambda x: x["score"], reverse=True)
        ganador = candidatos[0]
        log_fn(f"\n3/4 GANADOR: {ganador['nombre']} ({ganador['p_spa_info']['codec'].upper()} | Score: {ganador['score']:.3f})")

        if ganador["es_lineal"]:
            log_fn(f"4/4 Creando MKV Dual SIN RECODIFICAR (-c:a copy | Offset {ganador['offset_med']:+.3f}s | Pista 1: {etiqueta_p1})...")
            crear_mkv_dual_directo(ruta_en, ganador["ruta_f"], ganador["p_spa_info"]["pos"], ganador["offset_med"], ruta_salida, prioridad_pista1=prioridad_pista1)
            modo_resumen = f"Copia directa ({ganador['p_spa_info']['codec'].upper()} original)"
            pista_vis = np.roll(ganador["y_spa_orig"], int(ganador["offset_med"] * sr_analisis))
        else:
            sr_nativo = ganador["p_spa_info"]["sample_rate"]
            es_stereo = ganador["p_spa_info"]["canales"] > 1
            log_fn(f"4/4 Ensamblando en calidad nativa ({sr_nativo}Hz) -> Codec: {codec_salida} (Pista 1: {etiqueta_p1})...")
            wav_nativo_in, wav_nativo_out = "_temp_ganador_nativo.wav", "_temp_final_lossless.wav"
            temp_files.extend([wav_nativo_in, wav_nativo_out])
            extraer_pista_wav(ganador["ruta_f"], ganador["p_spa_info"]["pos"], wav_nativo_in, sr=sr_nativo, aplicar_pal_ntsc=ganador["aplicar_pal"], mono=not es_stereo)
            y_nativo, _ = librosa.load(wav_nativo_in, sr=sr_nativo, mono=not es_stereo)
            num_m = int(ganador["dur_1080"] * sr_nativo)
            y_ensamblado = np.zeros((ganador["p_spa_info"]["canales"], num_m), dtype=np.float32) if es_stereo else np.zeros(num_m, dtype=np.float32)
            tramo_unico = [{"t_ini": 0.0, "t_fin": ganador["dur_ref"], "tiempos": ganador["tiempos_ancla"], "offsets": ganador["offsets_ancla"]}]
            ensamblar_tramos_en_buffer(y_ensamblado, y_nativo, sr_nativo, tramo_unico, es_cap1=True)
            wavfile.write(wav_nativo_out, sr_nativo, np.int16(np.clip(y_ensamblado.T if es_stereo else y_ensamblado, -1.0, 1.0) * 32767))
            crear_mkv_dual_lossless_tramos(ruta_en, wav_nativo_out, ruta_salida, prioridad_pista1=prioridad_pista1, codec_salida=codec_salida)
            modo_resumen = f"Montaje ({codec_salida} @ {sr_nativo}Hz)"
            pista_vis = np.zeros_like(y_1080_en)
            ensamblar_tramos_en_buffer(pista_vis, ganador["y_spa_orig"], sr_analisis, tramo_unico, es_cap1=True)

        ganador["pista"] = pista_vis
        generar_imagen_ondas(y_1080_en, candidatos, sr_analisis, ruta_imagen="comparativa_ondas.png")
        log_fn("COMPLETADO CON EXITO!")
        return True, f"Ganador: {ganador['nombre']} ({modo_resumen})"

    except Exception as e:
        log_fn(f"\nERROR: {e}")
        return False, str(e)
    finally:
        for f in temp_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass

def ejecutar_lote_pestanas(lista_configs, log_fn, on_exito, on_error, on_fin):
    try:
        log_fn("Cargando modelo neuronal Whisper (tiny) una sola vez para todo el lote...")
        modelo_idioma = WhisperModel("tiny", device="cpu", compute_type="int8")
        exitos = 0
        for i, cfg in enumerate(lista_configs):
            titulo = cfg.get("titulo_tab", f"Bloque {i+1}")
            log_fn(f"\n============================================================")
            log_fn(f"PROCESANDO LOTE [{i+1}/{len(lista_configs)}]: {titulo}")
            log_fn(f"============================================================")
            ok, msg = procesar_un_episodio(cfg, log_fn, modelo_idioma=modelo_idioma)
            if ok:
                exitos += 1
        on_exito(f"Lote finalizado: {exitos} de {len(lista_configs)} bloques completados.")
    except Exception as e:
        on_error(str(e))
    finally:
        on_fin()
