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

    if len(objetivo) <= len(plantilla) or len(plantilla) < sr_b * 3:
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
        corr = 0.65 * corr_e + 0.35 * corr_w

    mejor_idx = np.argmax(corr)
    conf = float(corr[mejor_idx])
    t_en = (r_ini + mejor_idx) / sr_b
    return t_en, conf

def detectar_desfase_interno_spa_eng(y_spa, y_eng, sr):
    if y_spa is y_eng:
        return 0.0
    desfases = []
    dur = len(y_spa) / sr
    for t_prueba in [300.0, 600.0, 1000.0, 1400.0, 1800.0, 2200.0]:
        if t_prueba + 40.0 < dur:
            t_hallado, conf = buscar_bloque_global(
                y_eng, y_spa, sr, t_prueba, 35.0, max(0.0, t_prueba - 15.0), min(dur, t_prueba + 45.0), solo_envolvente=True
            )
            if t_hallado is not None and conf > 0.25:
                desfases.append(t_hallado - t_prueba)
    return float(np.median(desfases)) if desfases else 0.0

def evaluar_sincronizacion_sin_perdida(y_1080_en, y_ref, y_spa, sr, ajuste_seg, nombre_fuente, log_fn, tiene_ingles=True, segs_1080_en=None, modelo_whisper=None):
    dur_ref = len(y_ref) / sr
    dur_1080 = len(y_1080_en) / sr

    desfase_interno = detectar_desfase_interno_spa_eng(y_spa, y_ref, sr) if tiene_ingles else 0.0
    if abs(desfase_interno) > 0.05:
        log_fn(f"   [{nombre_fuente}] Desfase interno SPA/ENG: {desfase_interno:+.3f}s")

    ajuste_total = ajuste_seg + desfase_interno
    solo_env = not tiene_ingles

    ventana_muestra = 28.0 if tiene_ingles else 60.0
    paso = 12.0 if tiene_ingles else 30.0
    umbral_conf = 0.42 if tiene_ingles else 0.28
    margen_busqueda = max(45.0, abs(dur_1080 - dur_ref) + 30.0)

    anclas = []
    for t_es in np.arange(0.0, dur_ref - ventana_muestra, paso):
        v_ini = max(0.0, t_es - margen_busqueda)
        v_fin = min(dur_1080, t_es + ventana_muestra + margen_busqueda)
        t_en, conf = buscar_bloque_global(y_1080_en, y_ref, sr, t_es, ventana_muestra, v_ini, v_fin, solo_envolvente=solo_env)
        if t_en is not None and conf > umbral_conf:
            anclas.append((t_es, (t_en - t_es) + ajuste_total, conf))

    if len(anclas) < 5:
        log_fn(f"   [{nombre_fuente}] Descartada: Pocas anclas fiables ({len(anclas)}).")
        return None

    mediana_global = float(np.median([a[1] for a in anclas]))
    anclas_limpias = [a for a in anclas if abs(a[1] - mediana_global) < 35.0]
    if len(anclas_limpias) < 5:
        log_fn(f"   [{nombre_fuente}] Descartada: Anclas inconsistentes.")
        return None

    anclas_estables = []
    for t_i, off_i, c_i in anclas_limpias:
        vecinos = [a[1] for a in anclas_limpias if abs(a[0] - t_i) <= 40.0]
        if abs(off_i - float(np.median(vecinos))) < 0.8:
            anclas_estables.append((t_i, off_i, c_i))

    if len(anclas_estables) < 5:
        anclas_estables = anclas_limpias

    tiempos_base = np.array([a[0] for a in anclas_estables])
    offsets_base = np.array([a[1] for a in anclas_estables])
    confs_base = np.array([a[2] for a in anclas_estables])

    indices_corte = [0]
    for i in range(len(offsets_base) - 1):
        if abs(offsets_base[i + 1] - offsets_base[i]) > 0.65:
            indices_corte.append(i + 1)
    indices_corte.append(len(offsets_base))

    # 1. Calcular primero todos los tiempos de corte exactos sin solapamientos
    fronteras = [0.0]
    for seg_idx in range(1, len(indices_corte) - 1):
        i_ini = indices_corte[seg_idx]
        t_prev, o_prev = tiempos_base[i_ini - 1], offsets_base[i_ini - 1]
        t_curr, o_curr = tiempos_base[i_ini], offsets_base[i_ini]
        mejor_t_corte = (t_prev + t_curr) / 2.0

        # Determinar segundo a segundo en la frontera [t_prev, t_curr] donde el audio deja de coincidir con o_prev y empieza a coincidir con o_curr
        mejor_t_corte = (t_prev + t_curr) / 2.0
        for t_sub in np.arange(t_prev + 1.0, t_curr, 1.0):
            i_o = int(t_sub * sr)
            f_o = min(len(y_ref), int((t_sub + 5.0) * sr))
            if f_o <= i_o + sr:
                continue
            trozo_ref = y_ref[i_o:f_o]
            if np.std(trozo_ref) < 1e-4:
                continue
            trozo_ref_n = (trozo_ref - np.mean(trozo_ref)) / (np.std(trozo_ref) + 1e-8)

            def corr_en_offset(off_test):
                i_d = int((t_sub + off_test) * sr)
                f_d = i_d + len(trozo_ref_n)
                if i_d < 0 or f_d > len(y_1080_en):
                    return -1.0
                trozo_d = y_1080_en[i_d:f_d]
                trozo_d_n = (trozo_d - np.mean(trozo_d)) / (np.std(trozo_d) + 1e-8)
                return float(np.mean(trozo_ref_n * trozo_d_n))

            c_prev = corr_en_offset(o_prev)
            c_curr = corr_en_offset(o_curr)
            # En cuanto la coincidencia con el nuevo acto supera claramente a la del anterior, fijar el corte justo antes
            if c_curr > 0.25 and c_curr > c_prev + 0.08:
                mejor_t_corte = max(t_prev + 0.5, float(t_sub - 0.5))
                break

        # Garantizar orden estrictamente creciente
        mejor_t_corte = max(fronteras[-1] + 1.0, mejor_t_corte)
        fronteras.append(mejor_t_corte)
    fronteras.append(dur_ref)

    # 2. Calcular rectas por acto y ajustar el fin de cada acto para evitar cualquier solapamiento en destino
    rectas = []
    for seg_idx in range(len(indices_corte) - 1):
        i_ini, i_fin = indices_corte[seg_idx], indices_corte[seg_idx + 1]
        t_seg, o_seg = tiempos_base[i_ini:i_fin], offsets_base[i_ini:i_fin]
        if len(t_seg) >= 3:
            pend, inter = np.polyfit(t_seg, o_seg, 1)
            pend = float(np.clip(pend, -0.0025, 0.0025))
            inter = float(np.median(o_seg - pend * t_seg))
        else:
            pend, inter = 0.0, float(np.median(o_seg))
        rectas.append((pend, inter))

    tiempos_ancla, offsets_ancla = [], []
    saltos_reales = len(indices_corte) - 2

    for seg_idx in range(len(rectas)):
        pend, inter = rectas[seg_idx]
        t_inicio_bloque = fronteras[seg_idx]
        t_fin_bloque = fronteras[seg_idx + 1]

        # Si el siguiente acto tiene un offset mas negativo (audio castellano sobrante),
        # recortar el final de este acto en origen para que no pise el inicio del siguiente en destino
        if seg_idx < len(rectas) - 1:
            pend_next, inter_next = rectas[seg_idx + 1]
            t_corte_next = fronteras[seg_idx + 1]
            dest_inicio_next = t_corte_next + (pend_next * t_corte_next + inter_next)
            # Resolver t_fin_real + (pend * t_fin_real + inter) = dest_inicio_next
            t_fin_exacto = (dest_inicio_next - inter) / (1.0 + pend)
            if t_inicio_bloque + 0.5 < t_fin_exacto < t_fin_bloque:
                t_fin_bloque = t_fin_exacto

        if t_fin_bloque <= t_inicio_bloque + 0.1:
            continue

        t_grid = np.linspace(t_inicio_bloque, t_fin_bloque, max(8, int((t_fin_bloque - t_inicio_bloque) / 2.0)))
        tiempos_ancla.extend(t_grid.tolist())
        offsets_ancla.extend((pend * t_grid + inter).tolist())

    tiempos_ancla, offsets_ancla = np.array(tiempos_ancla), np.array(offsets_ancla)
    cerca_mediana = np.abs(offsets_ancla - mediana_global) < 0.20
    if saltos_reales == 0 and float(np.mean(cerca_mediana)) >= 0.90 and abs(dur_1080 - dur_ref) < 2.5:
        offset_exacto = float(np.median(offsets_ancla[cerca_mediana]))
        es_lineal_directo = True
        offsets_ancla = np.full_like(offsets_ancla, offset_exacto)
        mediana_global = offset_exacto
    else:
        es_lineal_directo = False

    conf_media = float(np.mean(confs_base))
    score = conf_media * min(1.0, len(anclas_estables) / max(1, (dur_ref / paso))) * (1.50 if tiene_ingles else 1.0)
    modo_txt = "COPIA DIRECTA BIT-A-BIT" if es_lineal_directo else f"LINEAL POR MESETAS ({saltos_reales} cortes)"
    log_fn(f"   [{nombre_fuente}] Puntos: {len(anclas_estables)} | Conf: {conf_media:.3f} | Offset: {mediana_global:+.3f}s | {modo_txt} | Score: {score:.3f}")

    debug_info = {
        "fuente": nombre_fuente,
        "dur_1080_seg": round(dur_1080, 3),
        "dur_ref_seg": round(dur_ref, 3),
        "tiene_ingles": tiene_ingles,
        "desfase_interno_spa_eng": round(desfase_interno, 4),
        "es_lineal_directo": es_lineal_directo,
        "offset_med": round(mediana_global, 4),
        "anclas_brutas": [(round(float(a[0]), 2), round(float(a[1]), 3), round(float(a[2]), 3)) for a in anclas_estables],
        "anclas_finales": [(round(float(t), 2), round(float(o), 3)) for t, o in zip(tiempos_ancla, offsets_ancla)]
    }

    return {"tiempos_ancla": tiempos_ancla, "offsets_ancla": offsets_ancla, "offset_med": mediana_global, "es_lineal": es_lineal_directo, "score": score, "dur_ref": dur_ref, "dur_1080": dur_1080, "debug_info": debug_info}








