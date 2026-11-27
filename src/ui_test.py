"""
Interface de testes em Tkinter.

Telas:
  1. Início      -> abrir imagem
  2. Processos   -> info da imagem, conversão para cinza, lista de processos e parâmetros
  3. Resultado   -> entrada x filtrada, imagens acessórias, histogramas, métricas

Os processos podem ser encadeados: na tela de resultado, "Usar como nova entrada"
confirma o passo no histórico e o resultado passa a ser a entrada do próximo processo.
"""
import base64
import os
import sys
import tkinter as tk
from dataclasses import dataclass
from typing import Any
from tkinter import filedialog, font, messagebox, ttk

import cv2
import numpy as np

from ops.color import to_gray
from core.io import load_image, save_image
from core.models import CATEGORIES, Process, ProcessResult
from core.processes import available_processes

APP_NAME = "PixelLab"
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")

ALL = "Todos"         # opção do filtro de categorias que mostra tudo
MAIN_SIZE = 420        # tamanho máximo das imagens principais (px)
ACCESSORY_SIZE = 240   # tamanho máximo das imagens acessórias e da prévia


# --- Utilitários de exibição ------------------------------------------

def to_photo(image: np.ndarray, max_size: int) -> tk.PhotoImage:
    """Converte um array do OpenCV em PhotoImage, reduzindo se for maior que max_size."""
    h, w = image.shape[:2]
    scale = min(max_size / w, max_size / h, 1.0)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    # Codificar como PNG evita depender do Pillow e já trata a ordem BGR
    _, buffer = cv2.imencode(".png", image)
    return tk.PhotoImage(data=base64.b64encode(buffer).decode())


def histogram_canvas(parent, hist: np.ndarray, width=512, height=140) -> tk.Canvas:
    """Desenha um histograma de 256 posições em barras."""
    margin = 16
    canvas = tk.Canvas(parent, width=width, height=height + margin,
                       bg="white", highlightthickness=1, highlightbackground="#bbb")
    peak = hist.max() or 1
    bar = width / 256
    for i, value in enumerate(hist):
        if value:
            top = height - value / peak * (height - 4)
            canvas.create_rectangle(i * bar, top, (i + 1) * bar, height,
                                    fill="#4a6fa5", outline="")
    canvas.create_text(2, height + 2, text="0", anchor="nw", font=("TkSmallCaptionFont",))
    canvas.create_text(width - 2, height + 2, text="255", anchor="ne", font=("TkSmallCaptionFont",))
    return canvas


@dataclass
class Step:
    """Um processo aplicado: o que foi feito, com quê e o que saiu."""
    process: Process
    values: dict[str, Any]
    result: ProcessResult
    source: np.ndarray            # imagem que entrou no processo (já convertida, se for o caso)
    prev_working: np.ndarray      # entrada de trabalho antes do passo (para desfazer)
    prev_convert: bool            # estado da conversão para cinza antes do passo


def describe_values(process: Process, values: dict) -> str:
    labels = {p.name: p.label for p in process.params}
    return "   ".join(f"{labels[k]} = {round(v, 2) if isinstance(v, float) else v}"
                      for k, v in values.items())


class ScrollFrame(ttk.Frame):
    """Frame com barra de rolagem vertical. Coloque os widgets em `self.inner`."""

    def __init__(self, parent):
        super().__init__(parent)
        canvas = tk.Canvas(self, highlightthickness=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.inner = ttk.Frame(canvas)

        self.inner.bind("<Configure>",
                        lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.inner, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")

        # Roda do mouse (Windows/macOS usam <MouseWheel>, Linux usa Button-4/5)
        def scroll(step):
            canvas.yview_scroll(step, "units")

        canvas.bind_all("<MouseWheel>", lambda e: scroll(-1 if e.delta > 0 else 1))
        canvas.bind_all("<Button-4>", lambda e: scroll(-1))
        canvas.bind_all("<Button-5>", lambda e: scroll(1))
        self.bind("<Destroy>", lambda e: [canvas.unbind_all(s) for s in
                                          ("<MouseWheel>", "<Button-4>", "<Button-5>")])


# --- Aplicação --------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PixelLab.App")
        super().__init__()
        self.title(APP_NAME)
        self.load_icon()
        self.geometry("1920x1080")   # tamanho de reserva (se não der para maximizar)
        self.maximize()

        bold = font.nametofont("TkDefaultFont").copy()
        bold.configure(weight="bold", size=bold.cget("size") + 1)
        ttk.Style(self).configure("Title.TLabel", font=bold)

        # Estado
        self.path = None
        self.original = None                       # imagem como foi carregada
        self.working = None                        # entrada atual (resultado do último passo confirmado)
        self.history: list[Step] = []              # passos confirmados
        self.convert_var = tk.BooleanVar(value=False)
        self.process = None                        # processo selecionado
        self.category_var = tk.StringVar(value=ALL)  # categoria exibida na lista
        self.category_buttons = {}                 # categoria -> botão
        self.param_vars = {}                       # nome -> (Param, variável Tk)
        self.last_values = {}                      # nome do processo -> últimos valores usados
        self.result = None

        self.container = ttk.Frame(self, padding=12)
        self.container.pack(fill="both", expand=True)
        self.show_start()

    def load_icon(self):
        """Ícone da janela e da barra de tarefas (assets/icon.png). Sem o arquivo, usa o padrão."""
        try:
            self.icon = tk.PhotoImage(file=ICON_PATH)   # guarda a referência
            self.iconphoto(True, self.icon)             # True = vale também para janelas filhas
        except tk.TclError:
            pass

    def maximize(self):
        """Janela maximizada: ocupa a tela toda, mas a barra de tarefas continua visível."""
        try:
            self.state("zoomed")                 # Windows e macOS
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)  # Linux (X11)
            except tk.TclError:
                pass                              # mantém o geometry()

    # Imagem efetivamente usada nos processos (convertida, se marcado)
    @property
    def image(self) -> np.ndarray:
        return to_gray(self.working) if self.convert_var.get() else self.working

    @property
    def is_gray(self) -> bool:
        return self.image.ndim == 2

    def clear(self):
        for widget in self.container.winfo_children():
            widget.destroy()

    def top_bar(self, back_command, title):
        bar = ttk.Frame(self.container)
        bar.pack(fill="x", pady=(0, 10))
        ttk.Button(bar, text="← Voltar", command=back_command).pack(side="left")
        ttk.Label(bar, text=title, style="Title.TLabel").pack(side="left", padx=12)
        return bar

    def image_panel(self, parent, title, image, size):
        frame = ttk.Frame(parent, padding=6)
        ttk.Label(frame, text=title, style="Title.TLabel").pack()
        photo = to_photo(image, size)
        label = ttk.Label(frame, image=photo)
        label.image = photo            # mantém a referência (senão o Tk apaga a imagem)
        label.pack()
        return frame

    # --- Tela 1: início ---------------------------------------------

    def show_start(self):
        self.clear()
        box = ttk.Frame(self.container)
        box.place(relx=0.5, rely=0.45, anchor="center")
        ttk.Label(box, text="Selecione uma imagem para começar",
                  style="Title.TLabel").pack(pady=10)
        ttk.Button(box, text="Abrir imagem...", command=self.open_file).pack()

    def open_file(self):
        path = filedialog.askopenfilename(title="Abrir imagem", filetypes=[
            ("Imagens", "*.png *.jpg *.jpeg *.webp"),
            ("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("WebP", "*.webp"),
        ])
        if not path:
            return
        try:
            self.original = load_image(path)
        except ValueError as e:
            messagebox.showerror("Erro", str(e))
            return

        self.path = path
        self.working = self.original
        self.history = []
        self.convert_var.set(False)
        self.process = None
        self.show_menu()

    # --- Tela 2: processos ------------------------------------------

    def show_menu(self):
        self.clear()
        self.top_bar(self.show_start, os.path.basename(self.path))

        # Botões de categoria, fixos no topo (fora da área de rolagem)
        categories = ttk.Frame(self.container)
        categories.pack(fill="x", pady=(0, 10))
        self.category_buttons = {}
        for cat in (ALL, *CATEGORIES):
            button = ttk.Radiobutton(categories, text=cat, value=cat, style="Toolbutton",
                                     variable=self.category_var, command=self.refresh_menu)
            button.pack(side="left", padx=(0, 4))
            self.category_buttons[cat] = button

        body = ttk.Frame(self.container)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        history_box = ttk.LabelFrame(body, text="Histórico", padding=8)
        history_box.pack(side="right", fill="y")
        right = ttk.Frame(body, padding=(20, 0))
        right.pack(side="left", fill="both", expand=True)

        # Informações da imagem de entrada e conversão
        h, w = self.working.shape[:2]
        original_gray = self.working.ndim == 2
        ttk.Label(left, text=f"Tamanho: {w} x {h} px").pack(anchor="w")
        ttk.Label(left, text=f"Escala de cinza: {'sim' if original_gray else 'não'}").pack(anchor="w")
        check = ttk.Checkbutton(left, text="Converter para escala de cinza",
                                variable=self.convert_var, command=self.refresh_menu)
        check.pack(anchor="w", pady=6)
        if original_gray:
            check.state(["disabled"])

        # Lista de processos
        ttk.Label(left, text="Processos", style="Title.TLabel").pack(anchor="w", pady=(10, 4))
        self.listbox = tk.Listbox(left, width=34, exportselection=False, activestyle="none")
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        # Parâmetros, botão aplicar e prévia
        self.params_frame = ttk.LabelFrame(right, text="Parâmetros", padding=10)
        self.params_frame.pack(fill="x")
        self.apply_button = ttk.Button(right, text="Aplicar", command=self.apply)
        self.apply_button.pack(anchor="w", pady=10)
        self.preview_title = ttk.Label(right, style="Title.TLabel")
        self.preview_title.pack(anchor="w")
        self.preview = ttk.Label(right)
        self.preview.pack(anchor="w")

        # Histórico
        self.history_list = tk.Listbox(history_box, width=34, exportselection=False,
                                       activestyle="none")
        self.history_list.pack(fill="both", expand=True)
        self.history_list.bind("<Double-Button-1>", self.view_step)
        ttk.Label(history_box, text="Duplo clique para rever um passo").pack(anchor="w", pady=(4, 0))
        buttons = ttk.Frame(history_box)
        buttons.pack(fill="x", pady=(8, 0))
        self.undo_button = ttk.Button(buttons, text="Desfazer", command=self.undo)
        self.undo_button.pack(side="left")
        self.reset_button = ttk.Button(buttons, text="Reiniciar", command=self.reset)
        self.reset_button.pack(side="left", padx=6)
        self.refresh_history()

        self.refresh_menu()

    def refresh_menu(self):
        """Atualiza prévia e lista (chamado também ao marcar/desmarcar a conversão)."""
        n = len(self.history)
        self.preview_title.configure(
            text="Imagem original" if n == 0 else f"Entrada atual (após {n} passo{'s' if n > 1 else ''})")
        photo = to_photo(self.image, MAIN_SIZE)
        self.preview.configure(image=photo)
        self.preview.image = photo

        everything = available_processes(self.is_gray)

        # Desabilita categorias sem processos para esta imagem (ex.: Decomposição em cinza)
        for cat in CATEGORIES:
            has = any(p.category == cat for p in everything)
            self.category_buttons[cat].state(["!disabled"] if has else ["disabled"])
            if not has and self.category_var.get() == cat:
                self.category_var.set(ALL)

        chosen = self.category_var.get()
        self.available = (everything if chosen == ALL
                          else [p for p in everything if p.category == chosen])
        self.listbox.delete(0, "end")
        for p in self.available:
            self.listbox.insert("end", p.name)

        if self.process in self.available:
            i = self.available.index(self.process)
            self.listbox.selection_set(i)
            self.listbox.see(i)
        else:
            self.process = None
        self.build_params()

    def on_select(self, _event):
        selection = self.listbox.curselection()
        if selection:
            self.process = self.available[selection[0]]
            self.build_params()

    def build_params(self):
        for widget in self.params_frame.winfo_children():
            widget.destroy()
        self.param_vars = {}

        if self.process is None:
            ttk.Label(self.params_frame, text="Selecione um processo na lista.").pack(anchor="w")
            self.apply_button.state(["disabled"])
            return
        self.apply_button.state(["!disabled"])

        if not self.process.params:
            ttk.Label(self.params_frame, text="Este processo não tem parâmetros.").pack(anchor="w")
            return

        saved = self.last_values.get(self.process.name, {})
        for p in self.process.params:
            value = saved.get(p.name, p.default)
            row = ttk.Frame(self.params_frame)
            row.pack(fill="x", pady=3)

            if p.kind in ("int", "float"):
                var = tk.DoubleVar(value=value)
                ttk.Label(row, text=p.label, width=20).pack(side="left")
                tk.Scale(row, variable=var, from_=p.min, to=p.max, resolution=p.step,
                         orient="horizontal", length=320).pack(side="left")
            elif p.kind == "bool":
                var = tk.BooleanVar(value=value)
                ttk.Checkbutton(row, text=p.label, variable=var).pack(side="left")
            elif p.kind == "choice":
                var = tk.StringVar(value=value)
                ttk.Label(row, text=p.label, width=20).pack(side="left")
                ttk.Combobox(row, textvariable=var, values=p.choices,
                             state="readonly").pack(side="left")
            else:
                raise ValueError(f"Tipo de parâmetro desconhecido: {p.kind}")

            self.param_vars[p.name] = (p, var)

    def get_values(self) -> dict:
        values = {}
        for name, (p, var) in self.param_vars.items():
            value = var.get()
            values[name] = int(round(value)) if p.kind == "int" else value
        return values

    def apply(self):
        values = self.get_values()
        self.last_values[self.process.name] = values

        self.config(cursor="watch")
        self.update_idletasks()
        try:
            source = self.image
            result = self.process.apply(source, **values)
        except Exception as e:
            messagebox.showerror("Erro ao aplicar", str(e))
            return
        finally:
            self.config(cursor="")
        step = Step(self.process, values, result, source,
                    prev_working=self.working, prev_convert=self.convert_var.get())
        self.show_result(step)

    # --- Histórico ---------------------------------------------------

    def refresh_history(self):
        self.history_list.delete(0, "end")
        for i, step in enumerate(self.history, 1):
            text = f"{i}. {step.process.name}"
            if step.values:
                text += f"  ({describe_values(step.process, step.values)})"
            self.history_list.insert("end", text)
        state = ["!disabled"] if self.history else ["disabled"]
        self.undo_button.state(state)
        self.reset_button.state(state)

    def commit(self, step: Step):
        """Confirma o passo: o resultado vira a entrada do próximo processo."""
        self.history.append(step)
        self.working = step.result.image
        self.convert_var.set(False)   # o resultado já é a nova base
        self.show_menu()

    def undo(self):
        if not self.history:
            return
        step = self.history.pop()
        self.working = step.prev_working
        self.convert_var.set(step.prev_convert)
        self.show_menu()

    def reset(self):
        if not self.history:
            return
        if not messagebox.askyesno("Reiniciar", "Descartar todo o histórico e voltar à imagem original?"):
            return
        self.history = []
        self.working = self.original
        self.convert_var.set(False)
        self.show_menu()

    def view_step(self, _event):
        selection = self.history_list.curselection()
        if selection:
            self.show_result(self.history[selection[0]], committed=True)

    # --- Tela 3: resultado ------------------------------------------

    def show_result(self, step: Step, committed: bool = False):
        """`committed=True` é só visualização de um passo que já está no histórico."""
        self.clear()
        self.result = step.result
        result = step.result
        title = step.process.name
        if committed:
            title += f" (passo {self.history.index(step) + 1})"
        bar = self.top_bar(self.show_menu, title)

        save = ttk.Button(bar, text="Salvar resultado...", command=self.save)
        save.pack(side="right")
        if result.image is None:
            save.state(["disabled"])

        if not committed and result.image is not None:
            ttk.Button(bar, text="Usar como nova entrada",
                       command=lambda: self.commit(step)).pack(side="right", padx=8)

        if step.values:
            ttk.Label(bar, text=describe_values(step.process, step.values)).pack(side="left", padx=12)

        content = ScrollFrame(self.container)
        content.pack(fill="both", expand=True)
        inner = content.inner

        # Original x filtrada
        main = ttk.Frame(inner)
        main.pack(anchor="w")
        source_title = "Entrada (em cinza)" if step.prev_convert else "Entrada"
        self.image_panel(main, source_title, step.source, MAIN_SIZE).pack(side="left", padx=10)
        if result.image is not None:
            self.image_panel(main, "Filtrada", result.image, MAIN_SIZE).pack(side="left", padx=10)

        # Imagens acessórias
        if result.images:
            self.section(inner, "Imagens acessórias")
            row = ttk.Frame(inner)
            row.pack(anchor="w")
            for name, img in result.images.items():
                self.image_panel(row, name, img, ACCESSORY_SIZE).pack(side="left", padx=10)

        # Histogramas
        if result.histograms:
            self.section(inner, "Histogramas")
            row = ttk.Frame(inner)
            row.pack(anchor="w")
            for name, hist in result.histograms.items():
                frame = ttk.Frame(row, padding=6)
                frame.pack(side="left", padx=10)
                ttk.Label(frame, text=name, style="Title.TLabel").pack()
                histogram_canvas(frame, hist).pack()

        # Métricas
        if result.info:
            self.section(inner, "Informações")
            for name, value in result.info.items():
                ttk.Label(inner, text=f"{name}: {value}").pack(anchor="w", padx=16)

    def section(self, parent, title):
        ttk.Separator(parent).pack(fill="x", pady=(16, 6))
        ttk.Label(parent, text=title, style="Title.TLabel").pack(anchor="w", padx=10)

    def save(self):
        base = os.path.splitext(os.path.basename(self.path))[0]
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("Imagens PNG", "*.png")],
                                            initialfile=f"{base}_resultado.png")
        if not path:
            return
        try:
            save_image(path, self.result.image)
            messagebox.showinfo("Salvo", f"Imagem salva em:\n{path}")
        except ValueError as e:
            messagebox.showerror("Erro", str(e))