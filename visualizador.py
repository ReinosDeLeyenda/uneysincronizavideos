import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generar_imagen_ondas(y_1080_en, y_c1_spa, y_c1_eng, y_c2_spa, y_c2_eng, y_final_spa, sr, y_pares=None, ruta_imagen="comparativa_ondas.png"):
    """Genera una imagen PNG comparando todas las pistas con marcas cada 5 minutos."""
    paso = max(1, sr // 10)

    def envolvente(senal):
        if senal is None or len(senal) == 0:
            return np.zeros(1)
        recorte = senal[: (len(senal) // paso) * paso]
        bloques = recorte.reshape(-1, paso)
        return np.max(np.abs(bloques), axis=1)

    env_en = envolvente(y_1080_en)
    env_c1_spa = envolvente(y_c1_spa)
    env_c1_eng = envolvente(y_c1_eng)
    env_c2_spa = envolvente(y_c2_spa)
    env_c2_eng = envolvente(y_c2_eng)
    env_final = envolvente(y_final_spa)

    tiene_pares = y_pares is not None and len(y_pares) > 0
    num_paneles = 5 if tiene_pares else 4

    desplazamiento_c2 = len(env_en) / 1200.0
    t_en = np.arange(len(env_en)) / 600.0
    t_c1_spa = np.arange(len(env_c1_spa)) / 600.0
    t_c1_eng = np.arange(len(env_c1_eng)) / 600.0
    t_c2_spa = (np.arange(len(env_c2_spa)) / 600.0) + desplazamiento_c2
    t_c2_eng = (np.arange(len(env_c2_eng)) / 600.0) + desplazamiento_c2
    t_final = np.arange(len(env_final)) / 600.0

    fig, axes = plt.subplots(num_paneles, 1, figsize=(18, 2.5 * num_paneles), sharex=True, dpi=120)
    fig.patch.set_facecolor("#181818")
    fondo_ejes = "#222222"

    # 1. Referencia 1080p Inglés
    axes[0].set_facecolor(fondo_ejes)
    axes[0].plot(t_en, env_en, color="#4fc3f7", linewidth=0.5)
    axes[0].set_title("1. Pista Original 1080p (Inglés - Referencia Doble)", color="white", fontsize=11, pad=5)

    # 2. Capítulos antiguos - Castellano
    axes[1].set_facecolor(fondo_ejes)
    axes[1].plot(t_c1_spa, env_c1_spa, color="#ffb74d", linewidth=0.5, label="Cap. 1 Castellano")
    axes[1].plot(t_c2_spa, env_c2_spa, color="#ba68c8", linewidth=0.5, label="Cap. 2 Castellano")
    axes[1].set_title("2. Archivos Separados - Pistas en Castellano (#0:0)", color="white", fontsize=11, pad=5)
    axes[1].legend(loc="upper right", facecolor="#333333", labelcolor="white", fontsize=8)

    # 3. Capítulos antiguos - Inglés Aux
    axes[2].set_facecolor(fondo_ejes)
    axes[2].plot(t_c1_eng, env_c1_eng, color="#4db6ac", linewidth=0.5, label="Cap. 1 Inglés Aux")
    axes[2].plot(t_c2_eng, env_c2_eng, color="#f06292", linewidth=0.5, label="Cap. 2 Inglés Aux")
    axes[2].set_title("3. Archivos Separados - Pistas en Inglés de Referencia (#0:1)", color="white", fontsize=11, pad=5)
    axes[2].legend(loc="upper right", facecolor="#333333", labelcolor="white", fontsize=8)

    # 4. Pista resultante fusionada
    axes[3].set_facecolor(fondo_ejes)
    axes[3].plot(t_final, env_final, color="#81c784", linewidth=0.5)
    axes[3].set_title("4. Pista Castellano Fusionada y Sincronizada (Resultado Final)", color="white", fontsize=11, pad=5)

    # 5. Fuente alternativa ("Pares") si se ha seleccionado
    if tiene_pares:
        env_pares = envolvente(y_pares)
        t_pares = np.arange(len(env_pares)) / 600.0
        axes[4].set_facecolor(fondo_ejes)
        axes[4].plot(t_pares, env_pares, color="#ffd54f", linewidth=0.5)
        axes[4].set_title("5. Pares / Fuente Alternativa para Comparación", color="white", fontsize=11, pad=5)

    max_min = int(np.ceil(len(env_en) / 600.0)) + 1
    ticks_5m = np.arange(0, max_min, 5)
    etiquetas_5m = [f"{m}m" for m in ticks_5m]

    for idx, ax in enumerate(axes):
        ax.set_ylabel("Amplitud", color="#cccccc", fontsize=9)
        ax.tick_params(colors="#cccccc", labelsize=8, labelbottom=True)
        ax.set_xticks(ticks_5m)
        ax.set_xticklabels(etiquetas_5m)
        ax.grid(True, which="major", color="#444444", linestyle="--", linewidth=0.6)
        ax.set_ylim(0, 1.05)

    axes[-1].set_xlabel("Tiempo del episodio doble (Marcas cada 5 minutos)", color="white", fontsize=10, labelpad=6)

    plt.tight_layout()
    plt.savefig(ruta_imagen, facecolor=fig.get_facecolor())
    plt.close(fig)
