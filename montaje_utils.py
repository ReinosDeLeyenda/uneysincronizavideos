import os
import numpy as np
import librosa
from ffmpeg_utils import inspeccionar_pistas, extraer_pista_wav
from visualizador import generar_previsualizacion_previa
from idioma_utils import obtener_duracion_archivo

def ensamblar_tramos_en_buffer(destino, y_multicanal, sr_orig, tramos, es_cap1=False):
    es_stereo = y_multicanal.ndim > 1
    num_muestras_dest = destino.shape[1] if es_stereo else len(destino)
    max_orig = y_multicanal.shape[1] if es_stereo else len(y_multicanal)

    for tramo in tramos:
        t_ini_seg = tramo["t_ini"]
        t_fin_seg = tramo["t_fin"]
        tiempos_ancla = tramo["tiempos"]
        offsets_ancla = tramo["offsets"]

        primer_offset = float(offsets_ancla[0])
        t_inicio_real = t_ini_seg
        if es_cap1 and t_ini_seg == 0.0 and primer_offset > 0.2:
            t_inicio_real = max(0.0, t_ini_seg - primer_offset)

        paso_montaje = 5.0
        for t_es in np.arange(t_inicio_real, t_fin_seg, paso_montaje):
            dur_trozo = min(paso_montaje, t_fin_seg - t_es)
            offset_interp = float(np.interp(t_es, tiempos_ancla, offsets_ancla))
            t_dest = t_es + offset_interp

            if t_dest < 0:
                t_es += -t_dest
                dur_trozo -= -t_dest
                t_dest = 0.0
            if dur_trozo <= 0.05:
                continue

            i_o = int(t_es * sr_orig)
            f_o = min(max_orig, int((t_es + dur_trozo) * sr_orig))
            i_d = int(t_dest * sr_orig)
            f_d = min(num_muestras_dest, i_d + (f_o - i_o))
            lon = f_d - i_d

            if lon > 0:
                fade = min(int(0.02 * sr_orig), lon // 4)
                if es_stereo:
                    trozo = y_multicanal[:, i_o:i_o + lon].copy()
                    if fade > 0:
                        trozo[:, :fade] *= np.linspace(0, 1, fade)
                        trozo[:, -fade:] *= np.linspace(1, 0, fade)
                    destino[:, i_d:f_d] = trozo
                else:
                    trozo = y_multicanal[i_o:i_o + lon].copy()
                    if fade > 0:
                        trozo[:fade] *= np.linspace(0, 1, fade)
                        trozo[-fade:] *= np.linspace(1, 0, fade)
                    destino[i_d:f_d] = trozo

def generar_vista_previa_rapida(config, log_fn, on_exito, on_error, on_fin):
    sr_prev = 8000
    temp_files = []
    ruta_en = config["ruta_en"]
    rutas_fuentes = config["rutas_fuentes"]
    forzar_pal = config["pal_ntsc"]

    try:
        fps_en, _ = inspeccionar_pistas(ruta_en)
        log_fn("Generando vista previa rapida de ondas (sin sincronizar aun)...")

        wav_1080 = "_temp_prev_1080.wav"
        temp_files.append(wav_1080)
        extraer_pista_wav(ruta_en, 0, wav_1080, sr=sr_prev, aplicar_pal_ntsc=False, mono=True)
        y_1080_en, _ = librosa.load(wav_1080, sr=sr_prev)
        dur_1080 = len(y_1080_en) / sr_prev

        lista_previa = []
        for idx, ruta_f in enumerate(rutas_fuentes):
            nombre = os.path.basename(ruta_f)
            fps_f, pistas = inspeccionar_pistas(ruta_f)
            if not pistas:
                continue

            dur_f = obtener_duracion_archivo(ruta_f, dur_1080)
            ratio = dur_f / max(1.0, dur_1080)
            es_pal_real = (fps_f is not None and fps_en is not None and abs(fps_f - 25.0) < 0.2 and (23.9 < fps_en < 24.1) and (0.945 <= ratio <= 0.970))
            aplicar_pal = forzar_pal or es_pal_real

            p_sel = pistas[0]
            for p in pistas:
                if any(k in (p["lang"] + " " + p["title"]) for k in ["spa", "esp", "es", "castellano", "spanish"]):
                    p_sel = p
                    break

            log_fn(f"   Extrayendo onda de [{idx+1}/{len(rutas_fuentes)}]: {nombre} ({p_sel['desc']})...")
            wav_f = f"_temp_prev_f{idx}.wav"
            temp_files.append(wav_f)
            extraer_pista_wav(ruta_f, p_sel["pos"], wav_f, sr=sr_prev, aplicar_pal_ntsc=aplicar_pal, mono=True)
            y_f, _ = librosa.load(wav_f, sr=sr_prev)

            lista_previa.append({"nombre": nombre, "y": y_f, "info_pista": p_sel["desc"]})

        ruta_img = os.path.abspath("previsualizacion_ondas.png")
        generar_previsualizacion_previa(y_1080_en, lista_previa, sr_prev, ruta_imagen=ruta_img)
        log_fn(f"Vista previa guardada y abierta: {ruta_img}")
        os.startfile(ruta_img)
        on_exito("previsualizacion_ondas.png")

    except Exception as e:
        log_fn(f"ERROR en vista previa: {e}")
        on_error(str(e))
    finally:
        for f in temp_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
        on_fin()
