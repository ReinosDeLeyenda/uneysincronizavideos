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

def evaluar_sincronizacion_sin_perdida(y_1080_en, y_ref, y_spa, sr, ajuste_seg, nombre_fuente, log_fn, tiene_ingles=True):
    dur_ref = len(y_ref) / sr
    dur_1080 = len(y_1080_en) / sr

    desfase_interno = detectar_desfase_interno_spa_eng(y_spa, y_ref, sr) if tiene_ingles else 0.0
    if abs(desfase_interno) > 0.05:
        log_fn(f"   [{nombre_fuente}] Desfase interno SPA/ENG: {desfase_interno:+.3f}s")

    ajuste_total = ajuste_seg + desfase_interno
    solo_env = not tiene_ingles

    # Usar ventanas mas largas (45s) para evitar falsos positivos en fuentes solo castellano
    paso = 30.0
    ventana_muestra = 45.0
    anclas = []
    margen_busqueda = abs(dur_1080 - dur_ref) + 60.0

    for t_es in np.arange(0.0, dur_ref - ventana_muestra, paso):
        v_ini = max(0.0, t_es - margen_busqueda)
        v_fin = min(dur_1080, t_es + ventana_muestra + margen_busqueda)
        t_en, conf = buscar_bloque_global(y_1080_en, y_ref, sr, t_es, ventana_muestra, v_ini, v_fin, solo_envolvente=solo_env)
        if t_en is not None and conf > 0.20:
            offset = (t_en - t_es) + ajuste_total
            anclas.append((t_es, offset, conf))

    if len(anclas) < 4:
        log_fn(f"   [{nombre_fuente}] Descartada: No coincide con el episodio 1080p ({len(anclas)} anclas).")
        return None

    offsets_todos = np.array([a[1] for a in anclas])
    mediana_global = float(np.median(offsets_todos))

    # Filtrar outliers que se alejen mas de 25s de la mediana
    anclas_limpias = [a for a in anclas if abs(a[1] - mediana_global) < 25.0]
    if len(anclas_limpias) < 3:
        log_fn(f"   [{nombre_fuente}] Descartada: Anclas inconsistentes (posible capitulo distinto).")
        return None

    tiempos_ancla = np.array([a[0] for a in anclas_limpias])
    offsets_ancla = np.array([a[1] for a in anclas_limpias])
    confs_ancla = np.array([a[2] for a in anclas_limpias])

    # Comprobar si la mayoria de anclas coinciden en un offset constante (tolerancia 0.35s)
    cerca_mediana = np.abs(offsets_ancla - mediana_global) < 0.35
    proporcion_constante = float(np.mean(cerca_mediana))

    if proporcion_constante >= 0.70:
        # El desfase es constante en todo el episodio: usar mediana exacta y copia directa sin trocear
        offset_exacto = float(np.median(offsets_ancla[cerca_mediana]))
        es_lineal_directo = True
        offsets_ancla = np.full_like(offsets_ancla, offset_exacto)
        mediana_global = offset_exacto
    else:
        es_lineal_directo = False

    conf_media = float(np.mean(confs_ancla))
    cobertura = len(anclas_limpias) / max(1, (dur_ref / paso))
    bonus_idioma = 1.25 if tiene_ingles else 1.0
    score = conf_media * min(1.0, cobertura) * bonus_idioma

    modo_txt = "COPIA DIRECTA BIT-A-BIT" if es_lineal_directo else "MONTAJE POR TRAMOS (FLAC LOSSLESS)"
    log_fn(f"   [{nombre_fuente}] Puntos: {len(anclas_limpias)} | Conf: {conf_media:.3f} | Offset: {mediana_global:+.3f}s | {modo_txt} | Score: {score:.3f}")

    return {
        "tiempos_ancla": tiempos_ancla,
        "offsets_ancla": offsets_ancla,
        "offset_med": mediana_global,
        "es_lineal": es_lineal_directo,
        "score": score,
        "dur_ref": dur_ref,
        "dur_1080": dur_1080
    }

def calcular_anclas_segmento(y_1080_en, y_ref, sr, t_inicio_seg, t_fin_seg, v_ini_en, v_fin_en, ajuste_total, solo_env):
    paso = 20.0
    ventana_muestra = 25.0
    anclas = []

    for t_es in np.arange(t_inicio_seg, t_fin_seg - ventana_muestra, paso):
        t_en, conf = buscar_bloque_global(y_1080_en, y_ref, sr, t_es, ventana_muestra, v_ini_en, v_fin_en, solo_envolvente=solo_env)
        if t_en is not None:
            offset = (t_en - t_es) + ajuste_total
            anclas.append((t_es, offset, conf))

    if not anclas:
        return None, None, None

    offsets_todos = np.array([a[1] for a in anclas])
    mediana_global = float(np.median(offsets_todos))
    anclas_limpias = [a for a in anclas if abs(a[1] - mediana_global) < 40.0]
    if not anclas_limpias:
        anclas_limpias = anclas

    tiempos = np.array([a[0] for a in anclas_limpias])
    offsets = np.array([a[1] for a in anclas_limpias])
    return tiempos, offsets, float(np.median(offsets))

def evaluar_capitulo_fusion(y_1080_en, y_ref, y_spa, sr, ajuste_seg, nombre_cap, log_fn, es_cap2=False, tiene_ingles=True):
    dur_cap = len(y_ref) / sr
    dur_1080 = len(y_1080_en) / sr

    desfase_interno = detectar_desfase_interno_spa_eng(y_spa, y_ref, sr) if tiene_ingles else 0.0
    if abs(desfase_interno) > 0.05:
        log_fn(f"   [{nombre_cap}] Desfase interno SPA/ENG: {desfase_interno:+.3f}s")

    ajuste_total = ajuste_seg + desfase_interno
    solo_env = not tiene_ingles

    if not es_cap2:
        v_ini_en, v_fin_en = 0.0, (dur_1080 / 2.0) + 120.0
        t_anc, off_anc, off_med = calcular_anclas_segmento(
            y_1080_en, y_ref, sr, 0.0, dur_cap - 70.0, v_ini_en, v_fin_en, ajuste_total, solo_env
        )
        if t_anc is None:
            raise RuntimeError(f"No se encontraron puntos de sincronizacion en {nombre_cap}.")
        log_fn(f"   {nombre_cap}: {len(t_anc)} puntos activos (Offset medio: {off_med:+.2f}s).")
        return [{"t_ini": 0.0, "t_fin": dur_cap - 70.0, "tiempos": t_anc, "offsets": off_anc}]
    else:
        v_ini_en, v_fin_en = (dur_1080 / 2.0) - 240.0, dur_1080
        fin_util_c2 = dur_cap - 55.0
        t_b, off_b, med_b = calcular_anclas_segmento(
            y_1080_en, y_ref, sr, 285.0, fin_util_c2, v_ini_en, v_fin_en, ajuste_total, solo_env
        )
        if t_b is None:
            raise RuntimeError(f"No se encontraron puntos en el cuerpo de {nombre_cap}.")

        inicio_esp_prologo = med_b + 104.0
        busq_p_ini = max(0.0, inicio_esp_prologo - 45.0)
        busq_p_fin = min(dur_1080, inicio_esp_prologo + 240.0)
        t_a, off_a, med_a = calcular_anclas_segmento(
            y_1080_en, y_ref, sr, 0.0, 181.0, busq_p_ini, busq_p_fin, ajuste_total, solo_env
        )
        log_fn(f"   {nombre_cap}: {len(t_a) if t_a is not None else 0} pts prologo ({med_a or 0:+.2f}s) + {len(t_b)} pts cuerpo ({med_b:+.2f}s).")
        tramos = []
        if t_a is not None:
            tramos.append({"t_ini": 0.0, "t_fin": 181.0, "tiempos": t_a, "offsets": off_a})
        tramos.append({"t_ini": 285.0, "t_fin": fin_util_c2, "tiempos": t_b, "offsets": off_b})
        return tramos
