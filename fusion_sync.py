import numpy as np

def calcular_anclas_segmento(buscar_fn, y_1080_en, y_ref, sr, t_inicio_seg, t_fin_seg, v_ini_en, v_fin_en, ajuste_total, solo_env):
    paso = 20.0
    ventana_muestra = 25.0
    anclas = []
    for t_es in np.arange(t_inicio_seg, t_fin_seg - ventana_muestra, paso):
        t_en, conf = buscar_fn(y_1080_en, y_ref, sr, t_es, ventana_muestra, v_ini_en, v_fin_en, solo_envolvente=solo_env)
        if t_en is not None:
            anclas.append((t_es, (t_en - t_es) + ajuste_total, conf))
    if not anclas:
        return None, None, None
    mediana_global = float(np.median([a[1] for a in anclas]))
    anclas_limpias = [a for a in anclas if abs(a[1] - mediana_global) < 40.0] or anclas
    tiempos = np.array([a[0] for a in anclas_limpias])
    offsets = np.array([a[1] for a in anclas_limpias])
    return tiempos, offsets, float(np.median(offsets))

def evaluar_capitulo_fusion(y_1080_en, y_ref, y_spa, sr, ajuste_seg, nombre_cap, log_fn, es_cap2=False, tiene_ingles=True):
    from audio_sync import buscar_bloque_global, detectar_desfase_interno_spa_eng
    dur_cap = len(y_ref) / sr
    dur_1080 = len(y_1080_en) / sr
    desfase_interno = detectar_desfase_interno_spa_eng(y_spa, y_ref, sr) if tiene_ingles else 0.0
    if abs(desfase_interno) > 0.05:
        log_fn(f"   [{nombre_cap}] Desfase interno SPA/ENG: {desfase_interno:+.3f}s")
    ajuste_total = ajuste_seg + desfase_interno
    solo_env = not tiene_ingles

    if not es_cap2:
        t_anc, off_anc, off_med = calcular_anclas_segmento(
            buscar_bloque_global, y_1080_en, y_ref, sr, 0.0, dur_cap - 70.0, 0.0, (dur_1080 / 2.0) + 120.0, ajuste_total, solo_env
        )
        if t_anc is None:
            raise RuntimeError(f"No se encontraron puntos de sincronizacion en {nombre_cap}.")
        log_fn(f"   {nombre_cap}: {len(t_anc)} puntos activos (Offset medio: {off_med:+.2f}s).")
        return [{"t_ini": 0.0, "t_fin": dur_cap - 70.0, "tiempos": t_anc, "offsets": off_anc}]
    else:
        fin_util_c2 = dur_cap - 55.0
        t_b, off_b, med_b = calcular_anclas_segmento(
            buscar_bloque_global, y_1080_en, y_ref, sr, 285.0, fin_util_c2, (dur_1080 / 2.0) - 240.0, dur_1080, ajuste_total, solo_env
        )
        if t_b is None:
            raise RuntimeError(f"No se encontraron puntos en el cuerpo de {nombre_cap}.")
        inicio_esp_prologo = med_b + 104.0
        t_a, off_a, med_a = calcular_anclas_segmento(
            buscar_bloque_global, y_1080_en, y_ref, sr, 0.0, 181.0,
            max(0.0, inicio_esp_prologo - 45.0), min(dur_1080, inicio_esp_prologo + 240.0), ajuste_total, solo_env
        )
        log_fn(f"   {nombre_cap}: {len(t_a) if t_a is not None else 0} pts prologo ({med_a or 0:+.2f}s) + {len(t_b)} pts cuerpo ({med_b:+.2f}s).")
        tramos = []
        if t_a is not None:
            tramos.append({"t_ini": 0.0, "t_fin": 181.0, "tiempos": t_a, "offsets": off_a})
        tramos.append({"t_ini": 285.0, "t_fin": fin_util_c2, "tiempos": t_b, "offsets": off_b})
        return tramos
