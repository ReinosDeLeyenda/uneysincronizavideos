import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generar_imagen_ondas(y_1080_en, candidatos, sr, ruta_imagen="comparativa_ondas.png"):
    paso = max(1, sr // 10)

    def envolvente(senal):
        if senal is None or len(senal) == 0:
            return np.zeros(1)
        recorte = senal[: (len(senal) // paso) * paso]
        bloques = recorte.reshape(-1, paso)
        return np.max(np.abs(bloques), axis=1)

    env_en = envolvente(y_1080_en)
    ganador = candidatos[0]
    env_ganador = envolvente(ganador["pista"])

    num_paneles = 2 + len(candidatos)
    t_en = np.arange(len(env_en)) / 600.0
    t_ganador = np.arange(len(env_ganador)) / 600.0

    fig, axes = plt.subplots(num_paneles, 1, figsize=(18, 2.2 * num_paneles), sharex=True, dpi=120)
    fig.patch.set_facecolor("#181818")
    fondo_ejes = "#222222"

    axes[0].set_facecolor(fondo_ejes)
    axes[0].plot(t_en, env_en, color="#4fc3f7", linewidth=0.5)
    axes[0].set_title("1. Pista Maestra 1080p (Ingles)", color="white", fontsize=11, pad=5)

    axes[1].set_facecolor(fondo_ejes)
    axes[1].plot(t_ganador, env_ganador, color="#81c784", linewidth=0.5)
    axes[1].set_title(f"2. RESULTADO GANADOR SINCRONIZADO -> {ganador['nombre']} (Score: {ganador['score']:.3f})", color="#81c784", fontsize=11, pad=5, fontweight="bold")

    colores = ["#ffb74d", "#ba68c8", "#4db6ac", "#f06292", "#ffd54f", "#90a4ae"]
    for idx, cand in enumerate(candidatos):
        ax = axes[2 + idx]
        env_c = envolvente(cand["y_spa_orig"])
        t_c = np.arange(len(env_c)) / 600.0
        color = colores[idx % len(colores)]
        ax.set_facecolor(fondo_ejes)
        ax.plot(t_c, env_c, color=color, linewidth=0.5)
        etiqueta_en = "Con Ref. Ingles" if cand["tiene_en"] else "Solo Castellano"
        ax.set_title(f"Candidato #{idx+1}: {cand['nombre']} [{etiqueta_en} | Score: {cand['score']:.3f} | Offset: {cand.get('offset_med', cand.get('offset', 0.0)):+.2f}s]", color="white", fontsize=10, pad=5)

    max_min = int(np.ceil(max(len(env_en), max(len(envolvente(c["y_spa_orig"])) for c in candidatos)) / 600.0)) + 1
    ticks_5m = np.arange(0, max_min, 5)
    etiquetas_5m = [f"{m}m" for m in ticks_5m]

    for ax in axes:
        ax.set_ylabel("Amplitud", color="#cccccc", fontsize=9)
        ax.tick_params(colors="#cccccc", labelsize=8, labelbottom=True)
        ax.set_xticks(ticks_5m)
        ax.set_xticklabels(etiquetas_5m)
        ax.grid(True, which="major", color="#444444", linestyle="--", linewidth=0.6)
        ax.set_ylim(0, 1.05)

    axes[-1].set_xlabel("Tiempo (Marcas cada 5 minutos)", color="white", fontsize=10, labelpad=6)

    plt.tight_layout()
    plt.savefig(ruta_imagen, facecolor=fig.get_facecolor())
    plt.close(fig)

def generar_previsualizacion_previa(y_1080_en, lista_previa, sr, ruta_imagen="previsualizacion_ondas.png"):
    """Genera y abre una grafica comparativa de todos los archivos antes de sincronizar."""
    paso = max(1, sr // 10)

    def envolvente(senal):
        if senal is None or len(senal) == 0:
            return np.zeros(1)
        recorte = senal[: (len(senal) // paso) * paso]
        bloques = recorte.reshape(-1, paso)
        return np.max(np.abs(bloques), axis=1)

    env_en = envolvente(y_1080_en)
    num_paneles = 1 + len(lista_previa)
    t_en = np.arange(len(env_en)) / 600.0

    fig, axes = plt.subplots(num_paneles, 1, figsize=(18, 2.2 * num_paneles), sharex=True, dpi=120)
    if num_paneles == 1:
        axes = [axes]
    fig.patch.set_facecolor("#181818")
    fondo_ejes = "#222222"

    axes[0].set_facecolor(fondo_ejes)
    axes[0].plot(t_en, env_en, color="#4fc3f7", linewidth=0.5)
    dur_en_min = len(y_1080_en) / sr / 60.0
    axes[0].set_title(f"BASE 1080p (Ingles) - Duracion: {dur_en_min:.2f} min", color="#4fc3f7", fontsize=11, pad=5, fontweight="bold")

    colores = ["#ffb74d", "#ba68c8", "#4db6ac", "#f06292", "#ffd54f", "#81c784"]
    max_len_env = len(env_en)

    for idx, item in enumerate(lista_previa):
        ax = axes[1 + idx]
        env_c = envolvente(item["y"])
        max_len_env = max(max_len_env, len(env_c))
        t_c = np.arange(len(env_c)) / 600.0
        color = colores[idx % len(colores)]
        ax.set_facecolor(fondo_ejes)
        ax.plot(t_c, env_c, color=color, linewidth=0.5)
        dur_min = len(item["y"]) / sr / 60.0
        diff_seg = (len(item["y"]) - len(y_1080_en)) / sr
        ax.set_title(f"Archivo #{idx+1}: {item['nombre']} | Pista: {item['info_pista']} | Duracion: {dur_min:.2f} min ({diff_seg:+.1f}s vs 1080p)", color="white", fontsize=10, pad=5)

    max_min = int(np.ceil(max_len_env / 600.0)) + 1
    ticks_5m = np.arange(0, max_min, 5)
    etiquetas_5m = [f"{m}m" for m in ticks_5m]

    for ax in axes:
        ax.set_ylabel("Amplitud", color="#cccccc", fontsize=9)
        ax.tick_params(colors="#cccccc", labelsize=8, labelbottom=True)
        ax.set_xticks(ticks_5m)
        ax.set_xticklabels(etiquetas_5m)
        ax.grid(True, which="major", color="#444444", linestyle="--", linewidth=0.6)
        ax.set_ylim(0, 1.05)

    axes[-1].set_xlabel("Tiempo (Marcas cada 5 minutos)", color="white", fontsize=10, labelpad=6)
    plt.tight_layout()
    plt.savefig(ruta_imagen, facecolor=fig.get_facecolor())
    plt.close(fig)


def generar_zoom_cortes_debug(y_1080_en, y_spa_orig, y_montaje, af_malla, sr, ruta_imagen="zoom_cortes.png"):
    """Genera graficas de alta resolucion (+-12s) alrededor de cada corte de acto detectado."""
    cortes_dest = []
    for i in range(1, len(af_malla)):
        t_prev, off_prev = af_malla[i - 1]
        t_curr, off_curr = af_malla[i]
        if abs(off_curr - off_prev) > 0.30:
            cortes_dest.append((t_curr + off_curr, t_curr, off_prev, off_curr))

    if not cortes_dest:
        return False

    # Limitar a maximo 8 cortes para que la imagen sea siempre nitida
    cortes_dest = cortes_dest[:8]
    n = len(cortes_dest)
    fig, axes = plt.subplots(n, 1, figsize=(16, 3.0 * n), dpi=130)
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("#181818")

    # Envolvente fina cada 20 ms (50 muestras por segundo)
    paso = max(1, sr // 50)
    def env_fina(sig):
        rec = sig[: (len(sig) // paso) * paso]
        return np.max(np.abs(rec.reshape(-1, paso)), axis=1)

    e_1080 = env_fina(y_1080_en)
    e_mont = env_fina(y_montaje)
    e_orig = env_fina(y_spa_orig)
    sr_e = 50.0

    for idx, (t_dest_corte, t_orig_corte, off1, off2) in enumerate(cortes_dest):
        ax = axes[idx]
        ax.set_facecolor("#222222")
        w_ini = max(0.0, t_dest_corte - 12.0)
        w_fin = min(len(e_1080) / sr_e, t_dest_corte + 12.0)

        i0, i1 = int(w_ini * sr_e), int(w_fin * sr_e)
        t_axis = np.arange(i0, i1) / sr_e

        # Desplazar visualmente la onda original con el offset previo para ver el salto antes del corte
        i0_o = max(0, int((w_ini - off1) * sr_e))
        i1_o = min(len(e_orig), i0_o + (i1 - i0))
        t_axis_o = t_axis[: (i1_o - i0_o)]

        ax.plot(t_axis, e_1080[i0:i1], color="#4fc3f7", linewidth=0.9, alpha=0.85, label="1. Master 1080p (Ingles)")
        ax.plot(t_axis, e_mont[i0:i1], color="#81c784", linewidth=0.9, alpha=0.85, label="2. Montaje Final (Espanol)")
        if len(t_axis_o) > 0:
            ax.plot(t_axis_o, -e_orig[i0_o:i1_o], color="#ffb74d", linewidth=0.8, alpha=0.75, label="3. Original sin cortar (invertido)")

        ax.axvline(t_dest_corte, color="#ff5252", linestyle="--", linewidth=1.4, label=f"Corte ({off1:+.2f}s -> {off2:+.2f}s)")
        ax.axhline(0, color="#555555", linewidth=0.6)

        m_c, s_c = int(t_dest_corte // 60), t_dest_corte % 60
        ax.set_title(f"ZOOM CORTE #{idx+1} en Destino {m_c:02d}:{s_c:05.2f} (Origen {int(t_orig_corte//60):02d}:{t_orig_corte%60:05.2f} | Salto: {off2-off1:+.2f}s)", color="white", fontsize=10, fontweight="bold")
        ax.set_ylabel("Amplitud", color="#cccccc", fontsize=8)
        ax.tick_params(colors="#cccccc", labelsize=8)
        ax.grid(True, color="#3a3a3a", linestyle=":", linewidth=0.6)
        ax.set_ylim(-1.05, 1.05)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, facecolor="#1e1e1e", edgecolor="#444444", labelcolor="white")

    axes[-1].set_xlabel("Tiempo en el Video 1080p (segundos)", color="white", fontsize=9)
    plt.tight_layout()
    plt.savefig(ruta_imagen, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True
