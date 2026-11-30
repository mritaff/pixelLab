"""
Interface de testes em Tkinter.

Telas:
  1. Início      -> abrir imagem
  2. Processos   -> info da imagem, conversão para cinza, lista de processos, parâmetros
                    e PRÉVIA ao vivo (atualiza enquanto os parâmetros são ajustados)
  3. Passo       -> revisão de um passo do histórico (duplo clique no histórico)

"Aplicar" coloca o resultado da prévia na pilha de processos (histórico) e ele passa a
ser a entrada do próximo processo. Processos sem imagem de saída (decomposições) mostram
as imagens acessórias embaixo da imagem de entrada e permitem salvá-las, mas não entram
na pilha.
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
from core.processes import PROCESSES, available_processes

APP_NAME = "PixelLab"
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")
FLOWER_PATH = os.path.join(os.path.dirname(ICON_PATH), "flower.png")

ALL = "Todos"         # opção do filtro de categorias que mostra tudo
MAIN_SIZE = 420        # tamanho máximo das imagens principais (px)
ACCESSORY_SIZE = 240   # tamanho máximo das imagens acessórias
PREVIEW_DELAY = 150    # ms de espera após o último ajuste antes de recalcular a prévia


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

        # Roda do mouse (Windows/macOS usam <MouseWheel>, Linux usa Button-4/5).
        # Só rola quando o ponteiro está sobre este frame (não atrapalha listas e sliders).
        def inside(event):
            try:
                widget = self.winfo_containing(event.x_root, event.y_root)
            except (KeyError, tk.TclError):
                return False
            while widget is not None:
                if widget is self:
                    return True
                widget = widget.master
            return False

        def scroll(event, step):
            if inside(event):
                canvas.yview_scroll(step, "units")

        canvas.bind_all("<MouseWheel>", lambda e: scroll(e, -1 if e.delta > 0 else 1))
        canvas.bind_all("<Button-4>", lambda e: scroll(e, -1))
        canvas.bind_all("<Button-5>", lambda e: scroll(e, 1))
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
        self.preview_job = None                    # id do after() pendente da prévia
        self.preview_key = None                    # (processo, valores) da prévia em cache
        self.preview_result = None                 # resultado em cache (é o que o Aplicar confirma)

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
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
            self.preview_job = None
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

        # Flor decorativa, reservada embaixo da lista de processos
        try:
            flower = tk.PhotoImage(file=FLOWER_PATH)
            flower_label = ttk.Label(left, image=flower)
            flower_label.image = flower
            flower_label.pack(side="bottom", pady=(8, 0))
        except tk.TclError:
            pass   # sem a imagem, o menu funciona normalmente

        # Lista de processos
        ttk.Label(left, text="Processos", style="Title.TLabel").pack(anchor="w", pady=(10, 4))
        self.listbox = tk.Listbox(left, width=34, exportselection=False, activestyle="none")
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        # Parâmetros: a caixa tem altura FIXA, calculada para o processo com mais parâmetros,
        # então o que fica embaixo (botão Aplicar e imagens) nunca muda de posição.
        self.params_frame = ttk.LabelFrame(right, text="Parâmetros", padding=10,
                                           height=self.params_box_height())
        self.params_frame.pack(fill="x")
        self.params_frame.pack_propagate(False)
        actions = ttk.Frame(right)
        actions.pack(fill="x", pady=8)
        self.apply_button = ttk.Button(actions, text="Aplicar", command=self.apply)
        self.apply_button.pack(side="left")
        self.status = ttk.Label(actions, foreground="#b00020")   # erros da prévia
        self.status.pack(side="left", padx=10)

        view = ScrollFrame(right)
        view.pack(fill="both", expand=True)
        main = ttk.Frame(view.inner)
        main.pack(anchor="nw")

        self.input_panel = ttk.Frame(main, padding=6)           # entrada atual
        self.input_panel.grid(row=0, column=0, sticky="n")
        self.preview_title = ttk.Label(self.input_panel, style="Title.TLabel")
        self.preview_title.pack()
        self.preview = ttk.Label(self.input_panel)
        self.preview.pack()

        self.out_panel = ttk.Frame(main, padding=6)              # prévia do resultado
        self.out_panel.grid(row=0, column=1, sticky="n", padx=10)
        ttk.Label(self.out_panel, text="Prévia", style="Title.TLabel").pack()
        self.out_label = ttk.Label(self.out_panel)
        self.out_label.pack()
        ttk.Button(self.out_panel, text="Salvar prévia...",
                   command=self.save_preview).pack(pady=(4, 0))

        # Imagens acessórias, histogramas e métricas ficam embaixo
        self.extras = ttk.Frame(view.inner)
        self.extras.pack(anchor="nw", fill="x")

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

    def params_box_height(self) -> int:
        """Altura da caixa de parâmetros: cabe o maior número de parâmetros de qualquer processo."""
        most = max((len(p.params) for p in PROCESSES), default=1) or 1
        probe = tk.Scale(self.container, orient="horizontal", length=320)   # a linha mais alta
        row = probe.winfo_reqheight() + 6                                    # + pady das linhas
        probe.destroy()
        return most * row + 20 + 24   # linhas + padding interno + título do LabelFrame

    def refresh_menu(self):
        """Atualiza prévia e lista (chamado também ao marcar/desmarcar a conversão)."""
        self.preview_key = None   # a entrada mudou: a prévia em cache não vale mais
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
            self.update_preview()
            return

        if not self.process.params:
            ttk.Label(self.params_frame, text="Este processo não tem parâmetros.").pack(anchor="w")
            self.update_preview()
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

            var.trace_add("write", self.schedule_preview)   # ajuste -> prévia
            self.param_vars[p.name] = (p, var)

        self.update_preview()

    def get_values(self) -> dict:
        values = {}
        for name, (p, var) in self.param_vars.items():
            value = var.get()
            values[name] = int(round(value)) if p.kind == "int" else value
        return values

    # --- Prévia ------------------------------------------------------

    def schedule_preview(self, *_):
        """Recalcula a prévia um instante depois do último ajuste (evita travar ao arrastar)."""
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
        self.preview_job = self.after(PREVIEW_DELAY, self.update_preview)

    def update_preview(self):
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
            self.preview_job = None

        result, error = None, ""
        if self.process is not None:
            values = self.get_values()
            self.last_values[self.process.name] = values
            key = (self.process.name, tuple(values.items()))
            if key == self.preview_key:                  # nada mudou: reaproveita
                result = self.preview_result
            else:
                try:
                    result = self.process.apply(self.image, **values)
                    self.preview_key, self.preview_result = key, result
                except Exception as e:
                    self.preview_key = self.preview_result = None
                    error = f"Não foi possível gerar a prévia: {e}"
        else:
            self.preview_key = self.preview_result = None
        self.show_preview(result, error)

    def show_preview(self, result: ProcessResult | None, error: str):
        self.status.configure(text=error)
        for widget in self.extras.winfo_children():
            widget.destroy()

        has_image = result is not None and result.image is not None
        if has_image:
            photo = to_photo(result.image, MAIN_SIZE)
            self.out_label.configure(image=photo)
            self.out_label.image = photo
            self.out_panel.grid()
        else:
            self.out_panel.grid_remove()
        # Decomposições não têm imagem de saída: nada para empilhar
        self.apply_button.state(["!disabled"] if has_image else ["disabled"])

        if result is not None:
            self.render_outputs(self.extras, result, self.process.name.replace(" ", "_"))

    def apply(self):
        """Confirma a prévia atual: ela entra na pilha e vira a entrada do próximo processo."""
        if self.process is None:
            return
        self.update_preview()   # garante prévia em dia (reaproveita o cache se não mudou)
        result = self.preview_result
        if result is None or result.image is None:
            return
        step = Step(self.process, self.get_values(), result, self.image,
                    prev_working=self.working, prev_convert=self.convert_var.get())
        self.commit(step)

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
            self.show_result(self.history[selection[0]])

    # --- Tela 3: revisão de um passo --------------------------------

    def show_result(self, step: Step):
        """Visualização de um passo que já está no histórico."""
        self.clear()
        result = step.result
        title = f"{step.process.name} (passo {self.history.index(step) + 1})"
        bar = self.top_bar(self.show_menu, title)

        save = ttk.Button(bar, text="Salvar resultado...",
                          command=lambda: self.save_as(result.image, "resultado"))
        save.pack(side="right")
        if result.image is None:
            save.state(["disabled"])

        if step.values:
            ttk.Label(bar, text=describe_values(step.process, step.values)).pack(side="left", padx=12)

        content = ScrollFrame(self.container)
        content.pack(fill="both", expand=True)
        inner = content.inner

        # Entrada x resultado
        main = ttk.Frame(inner)
        main.pack(anchor="w")
        source_title = "Entrada (em cinza)" if step.prev_convert else "Entrada"
        self.image_panel(main, source_title, step.source, MAIN_SIZE).pack(side="left", padx=10)
        if result.image is not None:
            self.image_panel(main, "Filtrada", result.image, MAIN_SIZE).pack(side="left", padx=10)

        self.render_outputs(inner, result, step.process.name.replace(" ", "_"))

    def render_outputs(self, parent, result: ProcessResult, prefix: str):
        """Imagens acessórias (com botões de salvar), histogramas e métricas."""
        if result.images:
            ttk.Separator(parent).pack(fill="x", pady=(16, 6))
            head = ttk.Frame(parent)
            head.pack(fill="x", padx=10)
            ttk.Label(head, text="Imagens acessórias", style="Title.TLabel").pack(side="left")
            ttk.Button(head, text="Salvar todas...",
                       command=lambda: self.save_all(result.images, prefix)).pack(side="left", padx=12)
            row = ttk.Frame(parent)
            row.pack(anchor="w")
            for name, img in result.images.items():
                panel = self.image_panel(row, name, img, ACCESSORY_SIZE)
                panel.pack(side="left", padx=10)
                ttk.Button(panel, text="Salvar...",
                           command=lambda n=name, i=img: self.save_as(i, f"{prefix}_{n}")
                           ).pack(pady=(4, 0))

        if result.histograms:
            self.section(parent, "Histogramas")
            row = ttk.Frame(parent)
            row.pack(anchor="w")
            for name, hist in result.histograms.items():
                frame = ttk.Frame(row, padding=6)
                frame.pack(side="left", padx=10)
                ttk.Label(frame, text=name, style="Title.TLabel").pack()
                histogram_canvas(frame, hist).pack()

        if result.info:
            self.section(parent, "Informações")
            for name, value in result.info.items():
                ttk.Label(parent, text=f"{name}: {value}").pack(anchor="w", padx=16)

    def section(self, parent, title):
        ttk.Separator(parent).pack(fill="x", pady=(16, 6))
        ttk.Label(parent, text=title, style="Title.TLabel").pack(anchor="w", padx=10)

    # --- Salvar -------------------------------------------------------

    def base_name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    def save_preview(self):
        if self.preview_result is not None and self.preview_result.image is not None:
            self.save_as(self.preview_result.image, self.process.name.replace(" ", "_"))

    def save_as(self, image: np.ndarray, name: str):
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("Imagens PNG", "*.png")],
                                            initialfile=f"{self.base_name()}_{name}.png")
        if not path:
            return
        try:
            save_image(path, image)
            messagebox.showinfo("Salvo", f"Imagem salva em:\n{path}")
        except ValueError as e:
            messagebox.showerror("Erro", str(e))

    def save_all(self, images: dict[str, np.ndarray], prefix: str):
        folder = filedialog.askdirectory(title="Pasta de destino")
        if not folder:
            return
        try:
            for name, image in images.items():
                save_image(os.path.join(folder, f"{self.base_name()}_{prefix}_{name}.png"), image)
            messagebox.showinfo("Salvo", f"{len(images)} imagens salvas em:\n{folder}")
        except ValueError as e:
            messagebox.showerror("Erro", str(e))
