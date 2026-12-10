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

