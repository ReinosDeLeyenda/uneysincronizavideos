import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os

from ffmpeg_utils import a_relativa, inspeccionar_pistas
from worker import ejecutar_proceso_completo

class SincronizadorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sincronizador Dual por Referencia Inglesa (1080p)")
        self.root.geometry("690x600")
        self.root.resizable(False, False)

        os.chdir(os.path.dirname(os.path.abspath(__file__)))

        self.ruta_en = tk.StringVar()
        self.ruta_es1 = tk.StringVar()
        self.ruta_es2 = tk.StringVar()
        self.ruta_pares = tk.StringVar()
        self.ruta_salida = tk.StringVar()

        self.usar_pista_inglesa_aux = tk.BooleanVar(value=True)
        self.convertir_pal_ntsc = tk.BooleanVar(value=False)
        self.umbral_silencio_db = tk.IntVar(value=-42)
        self.ajuste_manual_ms = tk.IntVar(value=0)

        self.crear_interfaz()

    def crear_interfaz(self):
        estilo = ttk.Style()
        estilo.configure("TButton", padding=5)
        estilo.configure("TLabel", font=("Segoe UI", 9))

        marco_archivos = ttk.LabelFrame(self.root, text=" 1. Selección de Archivos (Rutas Relativas) ", padding=10)
        marco_archivos.pack(fill="x", padx=15, pady=10)

        self.crear_fila_archivo(marco_archivos, "Vídeo Doble 1080p (Inglés):", self.ruta_en, 0, self.seleccionar_en)
        self.crear_fila_archivo(marco_archivos, "Vídeo Dual Cap. 1 (ES+EN):", self.ruta_es1, 1, lambda: self.seleccionar_archivo(self.ruta_es1))
        self.crear_fila_archivo(marco_archivos, "Vídeo Dual Cap. 2 (ES+EN):", self.ruta_es2, 2, lambda: self.seleccionar_archivo(self.ruta_es2))
        self.crear_fila_archivo(marco_archivos, "Pares / Fuente Alt. (Opcional):", self.ruta_pares, 3, lambda: self.seleccionar_archivo(self.ruta_pares, detectar_fps=False))
        self.crear_fila_archivo(marco_archivos, "Guardar Resultado Como:", self.ruta_salida, 4, self.seleccionar_salida, es_guardar=True)

        marco_opciones = ttk.LabelFrame(self.root, text=" 2. Ajustes de Sincronización ", padding=10)
        marco_opciones.pack(fill="x", padx=15, pady=5)

        ttk.Checkbutton(
            marco_opciones,
            text="Usar la pista en inglés interna de los capítulos antiguos como referencia exacta (si existe)",
            variable=self.usar_pista_inglesa_aux
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 5))

        ttk.Checkbutton(
            marco_opciones,
            text="Corregir velocidad PAL (25 fps) a NTSC (23.976 fps) — Se marca solo si detecta 25 fps",
            variable=self.convertir_pal_ntsc
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 8))

        ttk.Label(marco_opciones, text="Umbral silencio cortinillas (dB):").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(marco_opciones, from_=-65, to=-25, textvariable=self.umbral_silencio_db, width=7).grid(row=2, column=1, sticky="w", padx=(5, 20))

        ttk.Label(marco_opciones, text="Ajuste fino global (ms):").grid(row=2, column=2, sticky="w")
        ttk.Spinbox(marco_opciones, from_=-5000, to=5000, increment=50, textvariable=self.ajuste_manual_ms, width=7).grid(row=2, column=3, sticky="w", padx=5)

        self.btn_iniciar = ttk.Button(self.root, text="▶ SINCRONIZAR Y GENERAR COMPARATIVA", command=self.iniciar_hilo)
        self.btn_iniciar.pack(pady=10, ipadx=20, ipady=5)

        self.barra = ttk.Progressbar(self.root, mode="indeterminate")
        self.barra.pack(fill="x", padx=15, pady=(0, 10))

        marco_log = ttk.LabelFrame(self.root, text=" Registro del proceso ", padding=5)
        marco_log.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        self.texto_log = tk.Text(marco_log, height=10, state="disabled", bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 9))
        self.texto_log.pack(fill="both", expand=True)

    def crear_fila_archivo(self, padre, etiqueta, variable, fila, comando, es_guardar=False):
        ttk.Label(padre, text=etiqueta, width=28).grid(row=fila, column=0, sticky="w", pady=3)
        ttk.Entry(padre, textvariable=variable, width=48).grid(row=fila, column=1, padx=5, pady=3)
        texto_btn = "Guardar..." if es_guardar else "Examinar..."
        ttk.Button(padre, text=texto_btn, command=comando, width=11).grid(row=fila, column=2, pady=3)

    def seleccionar_en(self):
        ruta = filedialog.askopenfilename(initialdir=".", filetypes=[("Archivos de vídeo", "*.mkv *.mp4 *.avi *.mov"), ("Todos", "*.*")])
        if ruta:
            rel = a_relativa(ruta)
            self.ruta_en.set(rel)
            if not self.ruta_salida.get():
                base, _ = os.path.splitext(rel)
                self.ruta_salida.set(f"{base}_Dual_1080p.mkv")

    def seleccionar_archivo(self, variable, detectar_fps=True):
        ruta = filedialog.askopenfilename(initialdir=".", filetypes=[("Vídeos y Audios", "*.avi *.mkv *.mp4 *.mp3 *.ac3 *.aac *.wav"), ("Todos", "*.*")])
        if ruta:
            rel = a_relativa(ruta)
            variable.set(rel)
            if detectar_fps:
                fps_es, _, _ = inspeccionar_pistas(rel)
                fps_en, _, _ = inspeccionar_pistas(self.ruta_en.get()) if self.ruta_en.get() else (None, 0, None)
                if fps_es and fps_en and abs(fps_es - 25.0) < 0.1 and abs(fps_en - 23.976) < 0.1:
                    self.convertir_pal_ntsc.set(True)

    def seleccionar_salida(self):
        ruta = filedialog.asksaveasfilename(initialdir=".", defaultextension=".mkv", filetypes=[("Matroska Video", "*.mkv")])
        if ruta:
            self.ruta_salida.set(a_relativa(ruta))

    def log(self, mensaje):
        self.root.after(0, self._insertar_log, mensaje)

    def _insertar_log(self, mensaje):
        self.texto_log.config(state="normal")
        self.texto_log.insert("end", mensaje + "\n")
        self.texto_log.see("end")
        self.texto_log.config(state="disabled")

    def iniciar_hilo(self):
        if not all([self.ruta_en.get(), self.ruta_es1.get(), self.ruta_es2.get(), self.ruta_salida.get()]):
            messagebox.showwarning("Faltan archivos", "Selecciona los 3 archivos obligatorios y la ruta de salida.")
            return

        self.btn_iniciar.config(state="disabled")
        self.barra.start(15)
        self.texto_log.config(state="normal")
        self.texto_log.delete("1.0", "end")
        self.texto_log.config(state="disabled")

        config = {
            "ruta_en": self.ruta_en.get(),
            "ruta_es1": self.ruta_es1.get(),
            "ruta_es2": self.ruta_es2.get(),
            "ruta_pares": self.ruta_pares.get(),
            "ruta_salida": self.ruta_salida.get(),
            "pal_ntsc": self.convertir_pal_ntsc.get(),
            "umbral_db": self.umbral_silencio_db.get(),
            "ajuste_ms": self.ajuste_manual_ms.get(),
            "usar_aux": self.usar_pista_inglesa_aux.get(),
        }

        threading.Thread(
            target=ejecutar_proceso_completo,
            args=(
                config,
                self.log,
                lambda nombre: self.root.after(0, lambda n=nombre: messagebox.showinfo("Proceso finalizado", f"Guardado como:\n{n}")),
                lambda err: self.root.after(0, lambda m=err: messagebox.showerror("Error en el proceso", m)),
                lambda: self.root.after(0, self.restaurar_ui)
            ),
            daemon=True
        ).start()

    def restaurar_ui(self):
        self.barra.stop()
        self.btn_iniciar.config(state="normal")

if __name__ == "__main__":
    root = tk.Tk()
    app = SincronizadorApp(root)
    root.mainloop()
