import numpy as np
from scipy import signal

def buscar_bloque_global(y_ref, y_busq, sr, t_ini_busq, dur_busq, v_ini_ref, v_fin_ref, solo_envolvente=False):
    factor = 4 if sr >= 16000 else 1
    sr_b = sr // factor
    ref_b = y_ref[::factor]
    busq_b = y_busq[::factor]

    i_ini = int(t_ini_busq * sr_b)
    i_fin = min(len(busq_b), int((t_ini_busq + dur_busq) * sr_b))
    plantilla = busq_b[i_ini:i_fin]

    r_ini = max(0, int(v_ini_ref * sr_b))
    r_fin = min(len(ref_b), int(v_fin_ref * sr_b))
    objetivo = ref_b[r_ini:r_fin]

    if len(objetivo) <= len(plantilla) or len(plantilla) < sr_b * 5:
        return None, 0.0

    win = max(1, int(0.05 * sr_b))
    kernel = np.ones(win) / win
    env_a = np.convolve(np.abs(objetivo), kernel, mode="same")
    env_b = np.convolve(np.abs(plantilla), kernel, mode="same")

    env_a = (env_a - np.mean(env_a)) / (np.std(env_a) + 1e-8)
    env_b = (env_b - np.mean(env_b)) / (np.std(env_b) + 1e-8)
    corr_e = signal.correlate(env_a, env_b, mode="valid", method="fft") / len(env_b)

    if solo_envolvente:
        corr = corr_e
    else:
        a = (objetivo - np.mean(objetivo)) / (np.std(objetivo) + 1e-8)
        b = (plantilla - np.mean(plantilla)) / (np.std(plantilla) + 1e-8)
        corr_w = signal.correlate(a, b, mode="valid", method="fft") / len(b)
        corr = 0.75 * corr_e + 0.25 * corr_w

    mejor_idx = np.argmax(corr)
    conf = float(corr[mejor_idx])
    t_en = (r_ini + mejor_idx) / sr_b
    return t_en, conf

def detectar_desfase_interno_spa_eng(y_spa, y_eng, sr):
    if y_spa is y_eng:
        return 0.0
    desfases = []
    dur = len(y_spa) / sr
    for t_prueba in [300.0, 600.0, 1000.0, 1400.0]:
        if t_prueba + 40.0 < dur:
            t_hallado, conf = buscar_bloque_global(
                y_eng, y_spa, sr, t_prueba, 30.0, max(0.0, t_prueba - 15.0), min(dur, t_prueba + 45.0), solo_envolvente=True
            )
            if t_hallado is not None and conf > 0.20:
                desfases.append(t_hallado - t_prueba)
    return float(np.median(desfases)) if desfases else 0.0

def copiar_segmento(destino, origen, t_orig, t_dest, duracion, sr):
    if t_dest < 0:
        t_orig += -t_dest
        duracion -= -t_dest
        t_dest = 0.0
    if duracion <= 0.05:
        return

    i_o = int(t_orig * sr)
    f_o = min(len(origen), int((t_orig + duracion) * sr))
    i_d = int(t_dest * sr)
    f_d = min(len(destino), i_d + (f_o - i_o))
    lon = f_d - i_d

    if lon > 0:
        trozo = origen[i_o:i_o + lon].copy()
        fade = min(int(0.02 * sr), lon // 4)
        if fade > 0:
            trozo[:fade] *= np.linspace(0, 1, fade)
            trozo[-fade:] *= np.linspace(1, 0, fade)
        destino[i_d:f_d] = trozo

def _procesar_segmento_continuo(y_1080_en, y_antiguo_ref, y_antiguo_spa, pista_cap, sr, t_inicio_seg, t_fin_seg, v_ini_en, v_fin_en, ajuste_total_seg, solo_env=False):
    paso = 20.0
    ventana_muestra = 25.0
    anclas = []

    for t_es in np.arange(t_inicio_seg, t_fin_seg - ventana_muestra, paso):
        t_en, conf = buscar_bloque_global(y_1080_en, y_antiguo_ref, sr, t_es, ventana_muestra, v_ini_en, v_fin_en, solo_envolvente=solo_env)
        if t_en is not None:
            offset = (t_en - t_es) + ajuste_total_seg
            anclas.append((t_es, offset, conf))

    if not anclas:
        return 0, None

    # Filtrado por mediana local (permite saltos reales de escena extendida de ~30s pero elimina falsos positivos)
    offsets_todos = np.array([a[1] for a in anclas])
    mediana_global = float(np.median(offsets_todos))

    anclas_limpias = [a for a in anclas if abs(a[1] - mediana_global) < 40.0]
    if not anclas_limpias:
        anclas_limpias = anclas

    tiempos_ancla = np.array([a[0] for a in anclas_limpias])
    offsets_ancla = np.array([a[1] for a in anclas_limpias])

    # Si el primer punto válido empieza después de t_inicio_seg (ej. segundo 20s),
    # retroceder el arranque en el vídeo destino hasta 0.0s para evitar silencio inicial
    primer_offset = float(offsets_ancla[0])
    t_inicio_real_es = t_inicio_seg
    if t_inicio_seg == 0.0 and primer_offset > 0.2:
        t_inicio_real_es = max(0.0, t_inicio_seg - primer_offset)

    paso_montaje = 5.0
    for t_es in np.arange(t_inicio_real_es, t_fin_seg, paso_montaje):
        dur_trozo = min(paso_montaje, t_fin_seg - t_es)
        offset_interp = float(np.interp(t_es, tiempos_ancla, offsets_ancla))
        t_dest = t_es + offset_interp
        copiar_segmento(pista_cap, y_antiguo_spa, t_es, t_dest, dur_trozo, sr)

    return len(anclas_limpias), float(np.median(offsets_ancla))

def sincronizar_capitulo(y_1080_en, y_antiguo_ref, y_antiguo_spa, sr, umbral_db, v_ini_en, v_fin_en, ajuste_seg, nombre_cap, log_fn, es_cap2=False, tiene_ingles=True):
    dur_cap = len(y_antiguo_ref) / sr
    pista_cap = np.zeros_like(y_1080_en)

    desfase_interno = detectar_desfase_interno_spa_eng(y_antiguo_spa, y_antiguo_ref, sr) if tiene_ingles else 0.0
    if abs(desfase_interno) > 0.05:
        log_fn(f"       [!] Desfase interno SPA vs ENG en {nombre_cap}: {desfase_interno:+.3f}s (compensando)")

    ajuste_total = ajuste_seg + desfase_interno
    solo_env = not tiene_ingles

    if not es_cap2:
        # Cortar en dur_cap - 70s para evitar que los créditos finales del Cap 1 invadan el minuto 43:00
        n_anclas, off_c1 = _procesar_segmento_continuo(
            y_1080_en, y_antiguo_ref, y_antiguo_spa, pista_cap, sr,
            0.0, dur_cap - 70.0, v_ini_en, v_fin_en, ajuste_total, solo_env=solo_env
        )
        log_fn(f"       Capítulo 1: {n_anclas} puntos activos (Offset medio: {off_c1:+.2f}s).")
    else:
        fin_util_c2 = dur_cap - 55.0
        n_b, offset_cuerpo = _procesar_segmento_continuo(
            y_1080_en, y_antiguo_ref, y_antiguo_spa, pista_cap, sr,
            285.0, fin_util_c2, v_ini_en, v_fin_en, ajuste_total, solo_env=solo_env
        )
        if offset_cuerpo is not None:
            inicio_esperado_prologo = offset_cuerpo + 104.0
            busq_p_ini = max(0.0, inicio_esperado_prologo - 45.0)
            busq_p_fin = min(len(y_1080_en) / sr, inicio_esperado_prologo + 240.0)
        else:
            busq_p_ini, busq_p_fin = v_ini_en - 120.0, v_ini_en + 450.0

        n_a, offset_prologo = _procesar_segmento_continuo(
            y_1080_en, y_antiguo_ref, y_antiguo_spa, pista_cap, sr,
            0.0, 181.0, busq_p_ini, busq_p_fin, ajuste_total, solo_env=solo_env
        )
        log_fn(f"       Capítulo 2: {n_a} puntos prólogo ({offset_prologo:+.2f}s) + {n_b} puntos cuerpo ({offset_cuerpo:+.2f}s).")

    return pista_cap
