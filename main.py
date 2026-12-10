import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import re

from ffmpeg_utils import a_relativa
from worker import ejecutar_lote_pestanas, ejecutar_previsualizacion_previa

class PestanaEpisodio(ttk.Frame):
    def __init__(self, parent, app, nombre_tab="Episodio 1"):
        super().__init__(parent, padding=6)
        self.app = app
        self.root = app.root
        self.nombre_tab = nombre_tab

        self.ruta_en = tk.StringVar()
        self.ruta_salida = tk.StringVar()
        self.rutas_fuentes = []

        self.modo_var = tk.StringVar(value="competitivo")
        self.usar_pista_inglesa_aux = tk.BooleanVar(value=True)
        self.convertir_pal_ntsc = tk.BooleanVar(value=False)
        self.forzar_recod = tk.BooleanVar(value=False)
        self.generar_transcripcion = tk.BooleanVar(value=False)
        self.guardar_debug = tk.BooleanVar(value=False)
        self.ajuste_manual_ms = tk.IntVar(value=0)
        self.idioma_pista1_var = tk.StringVar(value="Espanol (Pista 1)")
        self.codec_var = tk.StringVar(value="FLAC Lossless")

        self.construir_ui()

    def construir_ui(self):
        marco_modo = ttk.LabelFrame(self, text=" Modo de Operacion ", padding=6)
        marco_modo.pack(fill="x", pady=(0, 5))

        ttk.Radiobutton(marco_modo, text="Evaluar multiples fuentes y elegir la mejor (1 ganador -> 1 video)", variable=self.modo_var, value="competitivo", command=self.actualizar_texto_modo).pack(anchor="w")
        ttk.Radiobutton(marco_modo, text="Unificar 2 archivos (Cap. 1 + Cap. 2) en 1 video doble", variable=self.modo_var, value="fusion", command=self.actualizar_texto_modo).pack(anchor="w", pady=(2, 0))

        marco_base = ttk.LabelFrame(self, text=" 1. Video Base 1080p (Ingles) y Salida ", padding=6)
        marco_base.pack(fill="x", pady=4)

        ttk.Label(marco_base, text="Master 1080p:", width=16).grid(row=0, column=0, sticky="w", pady=2)
        ent_en = ttk.Entry(marco_base, textvariable=self.ruta_en, width=48); ent_en.grid(row=0, column=1, padx=4, pady=2); ent_en.bind("<Return>", lambda e: self.establecer_en(self.ruta_en.get().strip("\"")))
        ttk.Button(marco_base, text="Examinar...", command=self.seleccionar_en, width=10).grid(row=0, column=2, pady=2)

        ttk.Label(marco_base, text="Guardar Como:", width=16).grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(marco_base, textvariable=self.ruta_salida, width=48).grid(row=1, column=1, padx=4, pady=2)
        ttk.Button(marco_base, text="Guardar...", command=self.seleccionar_salida, width=10).grid(row=1, column=2, pady=2)

        self.marco_fuentes = ttk.LabelFrame(self, text=" 2. Fuentes Candidatas / Doblajes ", padding=6)
        self.marco_fuentes.pack(fill="both", expand=True, pady=4)

        frame_lista = tk.Frame(self.marco_fuentes)
        frame_lista.pack(side="left", fill="both", expand=True)

        sb = ttk.Scrollbar(frame_lista)
        sb.pack(side="right", fill="y")
        self.lista_box = tk.Listbox(frame_lista, yscrollcommand=sb.set, font=("Segoe UI", 9), selectmode="extended")
        self.lista_box.pack(side="left", fill="both", expand=True)
        sb.config(command=self.lista_box.yview)

        frame_btn = tk.Frame(self.marco_fuentes)
        frame_btn.pack(side="right", fill="y", padx=(6, 0))
        ttk.Button(frame_btn, text="+ Anadir", command=self.anadir_fuentes, width=13).pack(pady=(0, 3))
        ttk.Button(frame_btn, text="Subir/Bajar", command=self.invertir_orden, width=13).pack(pady=3)
        ttk.Button(frame_btn, text="- Quitar", command=self.quitar_fuentes, width=13).pack(pady=3)
        ttk.Button(frame_btn, text="Limpiar", command=self.limpiar_fuentes, width=13).pack(pady=(3, 0))

        marco_op = ttk.LabelFrame(self, text=" 3. Ajustes de Audio y Codec ", padding=6)
        marco_op.pack(fill="x", pady=4)

        ttk.Checkbutton(marco_op, text="Usar pista inglesa interna como referencia exacta (si existe)", variable=self.usar_pista_inglesa_aux).grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(marco_op, text="Forzar conversion PAL (25fps) -> NTSC (23.976fps)", variable=self.convertir_pal_ntsc).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(marco_op, text="Forzar recodificacion al codec elegido", variable=self.forzar_recod).grid(row=1, column=2, columnspan=2, sticky="w")

        ttk.Label(marco_op, text="Codec Montaje:").grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Combobox(marco_op, textvariable=self.codec_var, values=["FLAC Lossless", "AC3 640k", "AC3 448k", "EAC3 640k", "AAC 320k"], state="readonly", width=15).grid(row=2, column=1, sticky="w", padx=4, pady=(4, 0))

        ttk.Label(marco_op, text="Pista 1:").grid(row=2, column=2, sticky="w", pady=(4, 0))
        ttk.Combobox(marco_op, textvariable=self.idioma_pista1_var, values=["Espanol (Pista 1)", "Ingles (Pista 1)"], state="readonly", width=16).grid(row=2, column=3, sticky="w", padx=4, pady=(4, 0))

        ttk.Label(marco_op, text="Ajuste fino (ms):").grid(row=3, column=0, sticky="w", pady=(4, 0))
        ttk.Spinbox(marco_op, from_=-5000, to=5000, increment=50, textvariable=self.ajuste_manual_ms, width=8).grid(row=3, column=1, sticky="w", padx=4, pady=(4, 0))
        ttk.Checkbutton(marco_op, text="Generar transcripcion comparativa (.txt)", variable=self.generar_transcripcion).grid(row=3, column=2, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(marco_op, text="Guardar informe debug (_debug.txt)", variable=self.guardar_debug).grid(row=4, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Spinbox(marco_op, from_=-5000, to=5000, increment=50, textvariable=self.ajuste_manual_ms, width=8).grid(row=3, column=1, sticky="w", padx=4, pady=(4, 0))

    def actualizar_texto_modo(self):
        if self.modo_var.get() == "fusion":
            self.marco_fuentes.config(text=" 2. Capitulos a Unificar (1o Cap.1 arriba, 2o Cap.2 abajo) ")
        else:
            self.marco_fuentes.config(text=" 2. Fuentes Candidatas / Doblajes ")

    def invertir_orden(self):
        if len(self.rutas_fuentes) >= 2:
            self.rutas_fuentes.reverse()
            self.lista_box.delete(0, "end")
            for r in self.rutas_fuentes:
                self.lista_box.insert("end", r)

    def establecer_en(self, ruta):
        rel = a_relativa(ruta)
        self.ruta_en.set(rel)
        base, _ = os.path.splitext(rel)
        if re.search(r'(1080p|720p|2160p|4k)', os.path.basename(base), re.IGNORECASE):
            self.ruta_salida.set(f"{base}_Dual.mkv")
        else:
            self.ruta_salida.set(f"{base}_Dual_1080p.mkv")

    def seleccionar_en(self):
        self.root.update()
        ruta = filedialog.askopenfilename(filetypes=[("Videos", "*.mkv *.mp4 *.avi *.mov"), ("Todos", "*.*")])
        if ruta:
            self.establecer_en(ruta)

    def anadir_lista_rutas(self, rutas):
        for r in rutas:
            rel = a_relativa(r)
            if rel not in self.rutas_fuentes:
                self.rutas_fuentes.append(rel)
                self.lista_box.insert("end", rel)

    def anadir_fuentes(self):
        self.root.update()
        rutas = filedialog.askopenfilenames(filetypes=[("Videos y Audios", "*.avi *.mkv *.mp4 *.mp3 *.ac3 *.aac *.wav"), ("Todos", "*.*")])
        self.anadir_lista_rutas(rutas)

    def quitar_fuentes(self):
        for idx in reversed(list(self.lista_box.curselection())):
            self.lista_box.delete(idx)
            del self.rutas_fuentes[idx]

    def limpiar_fuentes(self):
        self.lista_box.delete(0, "end")
        self.rutas_fuentes.clear()

    def seleccionar_salida(self):
        self.root.update()
        ruta = filedialog.asksaveasfilename(defaultextension=".mkv", filetypes=[("Matroska", "*.mkv")])
        if ruta:
            self.ruta_salida.set(a_relativa(ruta))

    def obtener_config(self):
        if not self.ruta_en.get() or not self.ruta_salida.get() or not self.rutas_fuentes:
            return None
        return {
            "titulo_tab": self.nombre_tab,
            "modo": self.modo_var.get(),
            "ruta_en": self.ruta_en.get(),
            "rutas_fuentes": list(self.rutas_fuentes),
            "ruta_salida": self.ruta_salida.get(),
            "pal_ntsc": self.convertir_pal_ntsc.get(),
            "forzar_recodificar": self.forzar_recod.get(),
            "generar_transcripcion": self.generar_transcripcion.get(),
            "guardar_debug": self.guardar_debug.get(),
            "codec_salida": self.codec_var.get(),
            "ajuste_ms": self.ajuste_manual_ms.get(),
            "usar_aux": self.usar_pista_inglesa_aux.get(),
            "prioridad_pista1": "eng" if "Ingles" in self.idioma_pista1_var.get() else "spa",
        }

class SincronizadorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sincronizador Dual 1080p por Lotes (Multi-Pestana)")
        self.root.geometry("1320x690")
        self.root.minsize(1150, 640)
        os.chdir(os.path.dirname(os.path.abspath(__file__)))

        self.pestanas = []
        self.crear_interfaz()
        self.nueva_pestana("Ep. 1")

    def crear_interfaz(self):
        contenedor = tk.Frame(self.root)
        contenedor.pack(fill="both", expand=True, padx=12, pady=10)

        panel_izq = tk.Frame(contenedor, width=670)
        panel_izq.pack(side="left", fill="y", padx=(0, 10))
        panel_izq.pack_propagate(False)

        barra_tabs = tk.Frame(panel_izq)
        barra_tabs.pack(fill="x", pady=(0, 5))
        ttk.Button(barra_tabs, text="+ Pestana", command=lambda: self.nueva_pestana(), width=11).pack(side="left", padx=(0, 4))
        ttk.Button(barra_tabs, text="x Cerrar Pestana", command=self.cerrar_pestana_actual, width=15).pack(side="left", padx=4)
        ttk.Button(barra_tabs, text="+ Auto-Lote Temporada", command=self.cargar_lote_automatico, width=21).pack(side="right")

        self.notebook = ttk.Notebook(panel_izq)
        self.notebook.pack(fill="both", expand=True)

        frame_accion = tk.Frame(panel_izq)
        frame_accion.pack(fill="x", pady=(6, 4))

        self.btn_prev = ttk.Button(frame_accion, text="ONDAS PESTANA", command=self.iniciar_previsualizacion)
        self.btn_prev.pack(side="left", expand=True, fill="x", padx=(0, 3), ipady=4)

        self.btn_actual = ttk.Button(frame_accion, text="SINCRONIZAR PESTANA", command=lambda: self.iniciar_lote(solo_actual=True))
        self.btn_actual.pack(side="left", expand=True, fill="x", padx=3, ipady=4)

        self.btn_todas = ttk.Button(frame_accion, text="PROCESAR TODAS LAS PESTANAS", command=lambda: self.iniciar_lote(solo_actual=False))
        self.btn_todas.pack(side="left", expand=True, fill="x", padx=(3, 0), ipady=4)

        self.barra = ttk.Progressbar(panel_izq, mode="indeterminate")
        self.barra.pack(fill="x", pady=(4, 0))

        marco_log = ttk.LabelFrame(contenedor, text=" Registro detallado del proceso ", padding=6)
        marco_log.pack(side="right", fill="both", expand=True)

        barra_top_log = tk.Frame(marco_log)
        barra_top_log.pack(fill="x", pady=(0, 4))
        ttk.Button(barra_top_log, text="Copiar registro", command=self.copiar_registro, width=16).pack(side="right")

        scroll_y = ttk.Scrollbar(marco_log)
        scroll_y.pack(side="right", fill="y")
        scroll_x = ttk.Scrollbar(marco_log, orient="horizontal")
        scroll_x.pack(side="bottom", fill="x")

        self.texto_log = tk.Text(marco_log, state="disabled", bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 10), wrap="none", yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        self.texto_log.pack(fill="both", expand=True)
        scroll_y.config(command=self.texto_log.yview)
        scroll_x.config(command=self.texto_log.xview)

    def nueva_pestana(self, titulo=None):
        if titulo is None:
            titulo = f"Ep. {len(self.pestanas) + 1}"
        tab = PestanaEpisodio(self.notebook, self, nombre_tab=titulo)
        self.pestanas.append(tab)
        self.notebook.add(tab, text=titulo)
        self.notebook.select(tab)
        return tab

    def cerrar_pestana_actual(self):
        if len(self.pestanas) <= 1:
            return
        idx = self.notebook.index(self.notebook.select())
        self.notebook.forget(idx)
        del self.pestanas[idx]

    def cargar_lote_automatico(self):
        masters = filedialog.askopenfilenames(title="1/2 Selecciona TODOS los videos Master 1080p", filetypes=[("Videos", "*.mkv *.mp4 *.avi"), ("Todos", "*.*")])
        if not masters:
            return
        doblajes = filedialog.askopenfilenames(title="2/2 Selecciona TODOS los archivos de doblaje candidatos", filetypes=[("Videos y Audios", "*.avi *.mkv *.mp4 *.mp3 *.ac3 *.aac *.wav"), ("Todos", "*.*")])
        if not doblajes:
            return

        if len(self.pestanas) == 1 and not self.pestanas[0].ruta_en.get():
            self.notebook.forget(0)
            self.pestanas.clear()

        def extraer_num_ep(nombre):
            m = re.search(r'(?:1x|2x|3x|4x|s\d+e|cap\.?\s*|ep\.?\s*)(\d{1,2})', nombre.lower())
            return int(m.group(1)) if m else None

        for idx, m_path in enumerate(sorted(masters)):
            nom_m = os.path.basename(m_path)
            num_m = extraer_num_ep(nom_m)
            etiqueta = f"Ep. {num_m:02d}" if num_m is not None else f"Lote {idx+1}"
            tab = self.nueva_pestana(etiqueta)
            tab.establecer_en(m_path)

            coincidentes = [d for d in doblajes if num_m is not None and extraer_num_ep(os.path.basename(d)) == num_m]
            tab.anadir_lista_rutas(coincidentes if coincidentes else doblajes)

        self.log(f"Lote creado: {len(masters)} pestanas generadas automaticamente.")

    def copiar_registro(self):
        texto = self.texto_log.get("1.0", "end").strip()
        if texto:
            self.root.clipboard_clear()
            self.root.clipboard_append(texto)
            self.root.update()

    def log(self, mensaje):
        self.root.after(0, self._insertar_log, mensaje)

    def _insertar_log(self, mensaje):
        self.texto_log.config(state="normal")
        self.texto_log.insert("end", mensaje + "\n")
        self.texto_log.see("end")
        self.texto_log.config(state="disabled")

    def _bloquear_ui(self, bloquear=True):
        st = "disabled" if bloquear else "normal"
        self.btn_prev.config(state=st)
        self.btn_actual.config(state=st)
        self.btn_todas.config(state=st)
        if bloquear:
            self.barra.start(15)
            self.texto_log.config(state="normal")
            self.texto_log.delete("1.0", "end")
            self.texto_log.config(state="disabled")
        else:
            self.barra.stop()

    def iniciar_previsualizacion(self):
        idx = self.notebook.index(self.notebook.select())
        tab = self.pestanas[idx]
        if not tab.ruta_en.get() or not tab.rutas_fuentes:
            messagebox.showwarning("Faltan datos", "Selecciona el master 1080p y al menos una fuente en la pestana actual.")
            return
        self._bloquear_ui(True)
        cfg = {"ruta_en": tab.ruta_en.get(), "rutas_fuentes": list(tab.rutas_fuentes), "pal_ntsc": tab.convertir_pal_ntsc.get()}
        threading.Thread(target=ejecutar_previsualizacion_previa, args=(cfg, self.log, lambda _: None, lambda e: self.root.after(0, lambda m=e: messagebox.showerror("Error", m)), lambda: self.root.after(0, lambda: self._bloquear_ui(False))), daemon=True).start()

    def iniciar_lote(self, solo_actual=True):
        tabs_a_procesar = [self.pestanas[self.notebook.index(self.notebook.select())]] if solo_actual else self.pestanas
        configs = []
        for t in tabs_a_procesar:
            cfg = t.obtener_config()
            if cfg is None:
                messagebox.showwarning("Pestana incompleta", f"La pestana '{t.nombre_tab}' no tiene master, salida o fuentes.")
                return
            configs.append(cfg)

        self._bloquear_ui(True)
        threading.Thread(
            target=ejecutar_lote_pestanas,
            args=(configs, self.log, lambda msg: self.root.after(0, lambda m=msg: messagebox.showinfo("Finalizado", m)), lambda err: self.root.after(0, lambda m=err: messagebox.showerror("Error", m)), lambda: self.root.after(0, lambda: self._bloquear_ui(False))),
            daemon=True
        ).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = SincronizadorApp(root)
    root.mainloop()








