"""
Interface principal em Tkinter.

Telas:
  1. Início      -> abrir imagem
  2. Processos   -> info da imagem, conversão para cinza, lista de processos, parâmetros
                    e PRÉVIA ao vivo (atualiza enquanto os parâmetros são ajustados)
  3. Passo       -> revisão de um passo do histórico (duplo clique no histórico)

"Aplicar" coloca o resultado da prévia na pilha de processos (histórico) e ele passa a
ser a entrada do próximo processo. Processos sem imagem de saída (decomposições) mostram
as imagens acessórias embaixo da imagem de entrada, cada uma com seu próprio "Aplicar".
"""
import base64
import os
import sys
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

import gui.theme as theme
from gui.theme import Frame, Label
from ops.color import to_gray
from ops.intensity import channel_histograms
from core.io import load_image, save_image
from core.models import CATEGORIES, Process, ProcessResult
from core.paths import resource_path
from core.processes import PROCESSES
from gui.logic import history_label, snap_to_step, unavailable_reason
from gui.loading import BackgroundRunner, LoadingOverlay

APP_NAME = "PixelLab"
ICON_PATH = resource_path("assets/icon.png")
FLOWER_PATH = resource_path("assets/flower.png")

ALL = "Todos"         # opção do filtro de categorias que mostra tudo
BASE_SIZE = 280        # tamanho base do quadro das imagens principais (px)
IMAGE_SCALE = 1.25     # escala de exibição das imagens (1.25 = 350 px; 1.5 = 420 px)
MAIN_SIZE = round(BASE_SIZE * IMAGE_SCALE)   # tamanho FIXO do quadro (px)
SLOT_HEIGHT = MAIN_SIZE + 40   # quadro da imagem + espaço dos botões
MIN_MAIN_SIZE = MAIN_SIZE
BUTTON_ROOM = 40       # espaço reservado no quadro, abaixo da imagem, para os botões
HEAD_HEIGHT = 54       # altura fixa do cabeçalho (título + parâmetros) de cada painel de imagem
DESC_WRAP = 230        # largura fixa (px) do texto da descrição
ACCESSORY_SIZE = 240   # tamanho máximo das imagens acessórias
PREVIEW_DELAY = 150    # ms de espera após o último ajuste antes de recalcular a prévia
ZOOM_STEP = 1.25       # fator de cada passo de zoom
ZOOM_MAX = 32.0        # ampliação máxima (3200%)
PARAMS_WIDTH = 270     # largura da caixa de parâmetros
PAD_S = 4
PAD_M = 8
PAD_L = 14
PARAM_PAD = PAD_S
TOOLTIP_DELAY = 600    # ms com o ponteiro parado até a dica aparecer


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


def histogram_image(hist: np.ndarray, width: int = 512, height: int = 140) -> np.ndarray:
    """Desenha um histograma de 256 posições em barras, como uma única imagem."""
    def bgr(color):
        return tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))

    image = np.full((height + 16, width, 3), bgr(theme.GAP), np.uint8)
    peak = hist.max() or 1
    bar = width / 256
    for i, value in enumerate(hist):
        if value:
            top = round(height - value / peak * (height - 4))
            image[top:height, round(i * bar):round((i + 1) * bar)] = bgr(theme.MUTED)
    for text, x in (("0", 2), ("255", width - 26)):
        cv2.putText(image, text, (x, height + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    bgr(theme.MUTED), 1, cv2.LINE_AA)
    return image


def channel_histogram_image(histograms: np.ndarray, width: int = 512,
                            height: int = 140) -> np.ndarray:
    """Desenha histogramas coloridos sobrepostos em B, G e R."""
    def bgr(color):
        return tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))

    image = np.full((height + 16, width, 3), bgr(theme.GAP), np.uint8)
    colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
    peak = max(int(hist.max()) for hist in histograms) or 1
    for channel, hist in enumerate(histograms):
        points = np.column_stack((
            np.linspace(0, width - 1, 256).round().astype(np.int32),
            height - 1 - np.rint(hist * (height - 4) / peak).astype(np.int32),
        ))
        cv2.polylines(image, [points], False, colors[channel], 1, cv2.LINE_AA)
    for text, x in (("0", 2), ("255", width - 26)):
        cv2.putText(image, text, (x, height + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    bgr(theme.MUTED), 1, cv2.LINE_AA)
    return image


def set_photo(label, image: np.ndarray, max_size: int):
    """Mostra a imagem num Label que já existe."""
    photo = to_photo(image, max_size)
    label.configure(image=photo)
    label.image = photo            # mantém a referência (senão o Tk apaga a imagem)


@dataclass(eq=False)   # compara por identidade: comparar as imagens geraria erro
class Step:
    """Um processo aplicado: o que foi feito, com quê e o que saiu."""
    process: Process
    values: dict[str, Any]
    result: ProcessResult
    source: np.ndarray            # imagem que entrou no processo (já convertida, se for o caso)
    prev_working: np.ndarray      # entrada de trabalho antes do passo (para desfazer)
    prev_convert: bool            # estado da conversão para cinza antes do passo
    output: str = ""              # imagem acessória aplicada (ex.: "R"); vazio = saída principal

    @property
    def name(self) -> str:
        return f"{self.process.name}: {self.output}" if self.output else self.process.name


def describe_values(process: Process, values: dict) -> str:
    labels = {p.name: p.label for p in process.params}
    return "   ".join(f"{labels[k]} = {round(v, 2) if isinstance(v, float) else v}"
                      for k, v in values.items())


def fixed_frame(parent, width: int, height: int) -> Frame:
    """Frame com tamanho fixo: o conteúdo não o redimensiona (o excesso é cortado)."""
    frame = Frame(parent, style="Workspace", width=width, height=height)
    frame.pack_propagate(False)
    return frame


class ScrollFrame(Frame):
    """Frame com barra de rolagem vertical. Coloque os widgets em `self.inner`."""

    def __init__(self, parent):
        super().__init__(parent, style="Workspace")
        self.canvas = canvas = tk.Canvas(self, highlightthickness=0, bg=theme.WORKSPACE)
        bar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.inner = Frame(canvas, style="Workspace")

        self.inner.bind("<Configure>",
                        lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.inner, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")


class ImageViewer(tk.Toplevel):
    """Janela de visualização ampliada: zoom com a roda do mouse e arraste para mover."""

    def __init__(self, parent, title: str, image: np.ndarray):
        super().__init__(parent)
        self.title(f"{title} - {APP_NAME}")
        self.geometry("1000x720")
        self.minsize(480, 320)
        self.image = image
        self.fitted = True      # acompanha o tamanho da janela até o usuário dar zoom
        self.scale = 1.0
        self.left = self.top = 0.0   # ponto da imagem no canto superior esquerdo
        self.drag = None
        self.job = None

        bar = Frame(self, padding=6)
        bar.pack(fill="x")
        for text, command in (("−", lambda: self.zoom(1 / ZOOM_STEP)),
                              ("+", lambda: self.zoom(ZOOM_STEP)),
                              ("Ajustar à janela", self.fit), ("100%", self.actual_size)):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=(0, 4))
        self.zoom_label = Label(bar)
        self.zoom_label.pack(side="left", padx=8)
        self.pixel_label = Label(bar)
        self.pixel_label.pack(side="right")

        self.canvas = tk.Canvas(self, bg=theme.WORKSPACE, highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.schedule())
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom(
            ZOOM_STEP if e.delta > 0 else 1 / ZOOM_STEP, e.x, e.y))
        self.canvas.bind("<Button-4>", lambda e: self.zoom(ZOOM_STEP, e.x, e.y))
        self.canvas.bind("<Button-5>", lambda e: self.zoom(1 / ZOOM_STEP, e.x, e.y))
        self.canvas.bind("<ButtonPress-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<Motion>", self.show_pixel)
        self.canvas.bind("<Leave>", lambda e: self.pixel_label.configure(text=""))
        for keys, command in ((("plus", "equal", "KP_Add"), lambda: self.zoom(ZOOM_STEP)),
                              (("minus", "KP_Subtract"), lambda: self.zoom(1 / ZOOM_STEP)),
                              (("Key-0", "KP_0"), self.fit), (("Key-1", "KP_1"), self.actual_size),
                              (("Escape", "Control-w", "Control-W"), self.destroy)):
            for key in keys:
                self.bind(f"<{key}>", lambda e, c=command: c())

    def destroy(self):
        if self.job is not None:
            self.after_cancel(self.job)
            self.job = None
        super().destroy()

    def set_image(self, image: np.ndarray):
        """Troca a imagem. Mantém zoom e posição se o tamanho for o mesmo."""
        if image.shape[:2] != self.image.shape[:2]:
            self.fitted = True
        self.image = image
        self.schedule()

    def size(self) -> tuple[int, int]:
        return max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)

    def fit_scale(self) -> float:
        (cw, ch), (h, w) = self.size(), self.image.shape[:2]
        return min(cw / w, ch / h, ZOOM_MAX)

    def fit(self):
        self.fitted = True
        self.schedule()

    def actual_size(self):
        self.zoom(1 / self.scale)

    def zoom(self, factor: float, x: float | None = None, y: float | None = None):
        """Multiplica o zoom mantendo fixo o ponto (x, y) do canvas (padrão: o centro)."""
        cw, ch = self.size()
        x, y = cw / 2 if x is None else x, ch / 2 if y is None else y
        smallest = min(self.fit_scale(), 1.0)
        new = min(max(self.scale * factor, smallest), ZOOM_MAX)
        self.left += x / self.scale - x / new
        self.top += y / self.scale - y / new
        self.scale, self.fitted = new, False
        self.schedule()

    def start_drag(self, event):
        self.drag = (event.x, event.y)

    def move(self, event):
        if self.drag is None:
            return
        self.left -= (event.x - self.drag[0]) / self.scale
        self.top -= (event.y - self.drag[1]) / self.scale
        self.drag = (event.x, event.y)
        self.fitted = False
        self.schedule()

    def show_pixel(self, event):
        x = int(np.floor(self.left + event.x / self.scale))
        y = int(np.floor(self.top + event.y / self.scale))
        h, w = self.image.shape[:2]
        text = ""
        if 0 <= x < w and 0 <= y < h:
            value = self.image[y, x]
            color = (f"intensidade = {value}" if self.image.ndim == 2 else
                     f"R = {value[2]}  G = {value[1]}  B = {value[0]}")
            text = f"({x}, {y})   {color}"
        self.pixel_label.configure(text=text)

    def schedule(self):
        # Junta vários eventos seguidos (arraste, roda) num único desenho
        if self.job is None:
            self.job = self.after_idle(self.draw)

    def draw(self):
        self.job = None
        (cw, ch), (h, w) = self.size(), self.image.shape[:2]
        if self.fitted:
            self.scale = self.fit_scale()

        def clamp(start, length, view):
            # Imagem menor que a janela fica centralizada; maior não sai das bordas
            return (length - view) / 2 if view >= length else min(max(start, 0), length - view)

        self.left = clamp(self.left, w, cw / self.scale)
        self.top = clamp(self.top, h, ch / self.scale)

        # Redimensiona só o trecho visível, para o zoom ser rápido em imagens grandes
        x0, y0 = max(int(self.left), 0), max(int(self.top), 0)
        x1 = min(int(np.ceil(self.left + cw / self.scale)), w)
        y1 = min(int(np.ceil(self.top + ch / self.scale)), h)
        size = (max(round((x1 - x0) * self.scale), 1), max(round((y1 - y0) * self.scale), 1))
        # Ao ampliar, vizinho mais próximo mostra os pixels como eles são
        mode = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_NEAREST
        view = cv2.resize(self.image[y0:y1, x0:x1], size, interpolation=mode)
        _, buffer = cv2.imencode(".pgm" if view.ndim == 2 else ".ppm", view)
        self.photo = tk.PhotoImage(master=self, data=buffer.tobytes())   # guarda a referência
        self.canvas.delete("all")
        self.canvas.create_image(round((x0 - self.left) * self.scale),
                                 round((y0 - self.top) * self.scale), anchor="nw", image=self.photo)
        self.zoom_label.configure(text=f"Zoom: {100 * self.scale:.0f}%")


class Slider(ttk.Scale):
    """Controle deslizante que respeita o passo do parâmetro e segue a variável."""

    def __init__(self, parent, param, var):
        super().__init__(parent, from_=param.min, to=param.max, value=var.get(),
                         orient="horizontal", takefocus=True)
        self.param, self.var = param, var
        var.trace_add("write", lambda *_: self.configure(value=var.get()))
        for event in ("<Button-1>", "<B1-Motion>"):
            self.bind(event, self.follow_pointer)
        for key, direction in (("Left", -1), ("Down", -1), ("Right", 1), ("Up", 1)):
            self.bind(f"<{key}>", lambda e, d=direction: self.move_to(var.get() + d * param.step))

    def follow_pointer(self, event):
        self.focus_set()
        return self.move_to(self.get(event.x, event.y))

    def move_to(self, value: float):
        p = self.param
        steps = round((float(value) - p.min) / p.step)
        value = min(max(round(p.min + steps * p.step, 6), p.min), p.max)
        if value != self.var.get():
            self.var.set(value)
        return "break"   # dispensa o comportamento padrão do ttk.Scale


class Tooltip:
    """Dica que aparece ao deixar o ponteiro parado sobre um widget."""

    def __init__(self, widget, text: str):
        self.widget, self.text = widget, text
        self.job = self.window = None
        widget.bind("<Enter>", self.schedule, add="+")
        for event in ("<Leave>", "<ButtonPress>", "<Destroy>"):
            widget.bind(event, self.hide, add="+")

    def schedule(self, _event):
        self.hide()
        self.job = self.widget.after(TOOLTIP_DELAY, self.show)

    def show(self):
        self.job = None
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.window.wm_geometry(f"+{x}+{y}")
        tk.Label(self.window, text=self.text, bg=theme.GAP, fg=theme.TEXT,
                 font="TkTooltipFont", borderwidth=0, padx=6, pady=2).pack()

    def hide(self, _event=None):
        if self.job is not None:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.window is not None:
            self.window.destroy()
            self.window = None


class OutputView(Frame):
    """Imagens acessórias (com botões), histogramas e métricas de um resultado."""

    def __init__(self, app, parent, result: ProcessResult, prefix: str, apply=None):
        super().__init__(parent, style="Workspace")
        self.app, self.result, self.prefix = app, result, prefix
        self.image_labels, self.hist_labels, self.info_labels = {}, {}, {}

        if result.images:
            head = self.section("Imagens acessórias")
            ttk.Button(head, text="Salvar todas...", style="Workspace.TButton",
                       command=lambda: app.save_all(self.result.images, self.prefix)
                       ).pack(side="left", padx=12)
            row = Frame(self, style="Workspace")
            row.pack(anchor="w")
            for name in result.images:
                self.add_image(row, name, apply)

        if result.histograms:
            self.section("Histogramas")
            row = Frame(self, style="Workspace")
            row.pack(anchor="w")
            for name in result.histograms:
                frame = Frame(row, padding=6, style="Workspace")
                frame.pack(side="left", padx=10)
                Label(frame, text=name, style="Workspace").pack(anchor="w")
                self.hist_labels[name] = Label(frame, style="Workspace")
                self.hist_labels[name].pack()

        if result.info:
            self.section("Informações")
            for name in result.info:
                self.info_labels[name] = Label(self, style="Workspace")
                self.info_labels[name].pack(anchor="w", padx=16)
        self.fill()

    def section(self, title):
        Frame(self, height=1, style="Gap").pack(fill="x", pady=(16, 6))
        head = Frame(self, style="Workspace")
        head.pack(fill="x", padx=10)
        Label(head, text=title, style="WorkspaceTitle").pack(side="left")
        return head

    def add_image(self, row, name, apply):
        panel = Frame(row, padding=6, style="Workspace")
        panel.pack(side="left", padx=10)
        Label(panel, text=name, style="Workspace").pack(anchor="w", pady=(0, 4))
        label = self.image_labels[name] = Label(panel, style="Workspace")
        label.pack(anchor="w")
        self.app.make_clickable(label, lambda: ImageViewer(self.app, name, self.result.images[name]))
        buttons = Frame(panel, style="Workspace")
        buttons.pack(anchor="w", pady=(4, 0))
        # Sem saída principal (decomposições), as acessórias podem ser aplicadas
        if apply is not None and self.result.image is None:
            button = ttk.Button(buttons, text="Aplicar", style="Workspace.TButton",
                                command=lambda: apply(name))
            button.pack(side="left", padx=(0, 6))
            Tooltip(button, f"Usar {name} como entrada do próximo processo")
        ttk.Button(buttons, text="Salvar...", style="Workspace.TButton",
                   command=lambda: self.app.save_as(self.result.images[name], f"{self.prefix}_{name}")
                   ).pack(side="left")

    def fill(self):
        image_count = max(1, len(self.result.images))
        available_width = self.app.center.winfo_width()
        image_size = min(
            ACCESSORY_SIZE, max(120, (available_width - 32 * image_count) // image_count))
        for name, label in self.image_labels.items():
            set_photo(label, self.result.images[name], image_size)
        chart_width = min(512, max(160, (available_width - 100) // 2))
        for name, label in self.hist_labels.items():
            chart = histogram_image(self.result.histograms[name], width=chart_width)
            set_photo(label, chart, chart_width)
        for name, label in self.info_labels.items():
            label.configure(text=f"{name}: {self.result.info[name]}")

    def update_result(self, result: ProcessResult, prefix: str) -> bool:
        """Troca o conteúdo sem recriar os widgets. False = a estrutura é outra."""
        def structure(r):
            return list(r.images), list(r.histograms), list(r.info), r.image is None

        if structure(result) != structure(self.result):
            return False
        self.result, self.prefix = result, prefix
        self.fill()
        return True


# --- Aplicação --------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        if sys.platform == "win32":
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except (AttributeError, OSError):
                pass
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PixelLab.App")
        super().__init__()
        self.title(APP_NAME)
        self.minsize(1100, 650)
        self.load_icon()
        self.geometry("1920x1080")   # tamanho de reserva (se não der para maximizar)
        self.maximize()

        theme.apply_theme(self)

        # Estado
        self.path = None
        self.original = None                       # imagem como foi carregada
        self.working = None                        # entrada atual (resultado do último passo confirmado)
        self.history: list[Step] = []              # passos confirmados
        self.redo_stack: list[Step] = []           # passos desfeitos (para refazer)
        self.saved = []                            # imagens já salvas em disco
        self.screen = "start"                      # tela atual: start, menu ou step
        self.convert_var = tk.BooleanVar(value=False)
        self.process = None                        # processo selecionado
        self.category_var = tk.StringVar(value=ALL)  # categoria exibida na lista
        self.param_vars = {}                       # nome -> (Param, variável Tk)
        self.last_values = {}                      # nome do processo -> últimos valores usados
        self.preview_job = None                    # id do after() pendente da prévia
        self.preview_key = None                    # (processo, valores) da prévia em cache
        self.preview_result = None                 # resultado em cache (é o que o Aplicar confirma)
        self.pending_key = None                    # (processo, valores) da prévia que está sendo calculada
        self.preview_waiters = []                  # o que fazer quando a prévia atual ficar pronta
        self.runner = None                         # roda os processos em segundo plano
        self.main_size = MIN_MAIN_SIZE
        self.main_resize_job = None

        self.params_process = None                 # processo com controles na caixa de parâmetros
        self.viewers = {}                          # "input"/"output" -> janela de zoom ao vivo
        self.process_var = tk.StringVar()          # processo marcado no menu Processos
        self.histograms_var = tk.BooleanVar(value=False)
        self.histogram_executor = ThreadPoolExecutor(max_workers=1)
        self.histogram_generation = 0
        self.histogram_poll_job = None
        self.histogram_future = None
        self.current_histograms = None

        self.build_menu_bar()
        self.bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)

        # Barra de status, sempre visível no rodapé
        footer = Frame(self, padding=(10, 3), style="Header")
        footer.pack(side="bottom", fill="x")
        self.message = Label(footer, style="Header")
        self.message.pack(side="left")
        self.image_info = Label(footer, style="Header")
        self.image_info.pack(side="right")

        self.host = Frame(self, style="Workspace")   # onde as telas são mostradas
        self.host.pack(fill="both", expand=True)
        self.container = None                        # tela atual (início ou processos)
        self.step_screen = None                      # revisão de um passo, por cima dos processos
        self.show_start()

    def destroy(self):
        if self.runner is not None:
            self.runner.cancel()
        for name in ("preview_job", "main_resize_job", "histogram_poll_job"):
            job = getattr(self, name, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(self, name, None)
        if self.histogram_executor is not None:
            self.histogram_executor.shutdown(wait=False, cancel_futures=True)
        super().destroy()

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

    # --- Barra de menus e atalhos -----------------------------------

    def build_menu_bar(self):
        bar = tk.Menu(self, tearoff=False)
        self.configure(menu=bar)

        self.file_menu = tk.Menu(bar, tearoff=False, postcommand=self.update_menu_states)
        self.file_menu.add_command(label="Abrir...", accelerator="Ctrl+O", command=self.open_file)
        self.file_menu.add_command(label="Salvar imagem atual...", accelerator="Ctrl+S",
                                   command=self.save_current)
        self.file_menu.add_command(label="Fechar imagem", accelerator="Ctrl+W",
                                   command=self.close_image)
        self.file_menu.add_separator()
        self.file_menu.add_command(label="Sair", accelerator="Ctrl+Q", command=self.quit_app)
        bar.add_cascade(label="Arquivo", menu=self.file_menu, underline=0)

        self.edit_menu = tk.Menu(bar, tearoff=False, postcommand=self.update_menu_states)
        self.edit_menu.add_command(label="Desfazer", accelerator="Ctrl+Z", command=self.undo)
        self.edit_menu.add_command(label="Refazer", accelerator="Ctrl+Y", command=self.redo)
        self.edit_menu.add_separator()
        self.edit_menu.add_command(label="Aplicar processo", accelerator="Ctrl+Enter",
                                   command=self.apply)
        self.edit_menu.add_command(label="Restaurar parâmetros", command=self.restore_params)
        self.edit_menu.add_separator()
        self.edit_menu.add_command(label="Reiniciar histórico...", command=self.reset)
        bar.add_cascade(label="Editar", menu=self.edit_menu, underline=0)

        self.view_menu = tk.Menu(bar, tearoff=False, postcommand=self.update_menu_states)
        self.view_menu.add_command(label="Ampliar entrada", accelerator="F2", command=self.zoom_input)
        self.view_menu.add_command(label="Ampliar prévia", accelerator="F3", command=self.zoom_output)
        self.view_menu.add_checkbutton(label="Mostrar histogramas",
                                       variable=self.histograms_var,
                                       command=self.toggle_histograms)
        bar.add_cascade(label="Exibir", menu=self.view_menu, underline=1)

        # Um submenu por categoria, montado a partir de PROCESSES
        process_menu = tk.Menu(bar, tearoff=False, postcommand=self.update_menu_states)
        self.process_entries = []    # (processo, submenu)
        for cat in CATEGORIES:
            submenu = tk.Menu(process_menu, tearoff=False)
            for p in PROCESSES:
                if p.category == cat:
                    submenu.add_radiobutton(label=p.name, value=p.name, variable=self.process_var,
                                            command=lambda p=p: self.choose_process(p))
                    self.process_entries.append((p, submenu))
            process_menu.add_cascade(label=cat, menu=submenu)
        bar.add_cascade(label="Processos", menu=process_menu, underline=0)

        help_menu = tk.Menu(bar, tearoff=False)
        help_menu.add_command(label="Atalhos de teclado", accelerator="F1", command=self.show_shortcuts)
        help_menu.add_command(label=f"Sobre o {APP_NAME}", command=self.show_about)
        bar.add_cascade(label="Ajuda", menu=help_menu, underline=1)

    def update_menu_states(self):
        """Habilita só o que faz sentido agora (chamado ao abrir um menu)."""
        def state(enabled):
            return "normal" if enabled else "disabled"

        on_menu = self.screen == "menu"
        for label in ("Salvar imagem atual...", "Fechar imagem"):
            self.file_menu.entryconfigure(label, state=state(self.original is not None))
        for label, enabled in {
            "Desfazer": self.history,
            "Refazer": self.redo_stack,
            "Aplicar processo": self.can_apply,
            "Restaurar parâmetros": self.param_vars,
            "Reiniciar histórico...": self.history,
        }.items():
            self.edit_menu.entryconfigure(label, state=state(on_menu and enabled))
        self.view_menu.entryconfigure("Ampliar entrada", state=state(on_menu))
        self.view_menu.entryconfigure("Ampliar prévia", state=state(on_menu and self.can_apply))
        self.view_menu.entryconfigure("Mostrar histogramas", state=state(on_menu))
        for p, submenu in self.process_entries:
            submenu.entryconfigure(p.name, state=state(on_menu and p.available_for(self.is_gray)))

    def bind_shortcuts(self):
        def bind(sequence, command, ignore_text_input=False):
            def handle(_event):
                if ignore_text_input:
                    try:
                        focus = self.focus_get()
                    except (KeyError, tk.TclError):
                        focus = None
                    if isinstance(focus, (tk.Entry, ttk.Entry, ttk.Combobox)):
                        return "break"
                command()
            self.bind(sequence, handle)

        # Com Caps Lock a letra chega maiúscula: registra as duas formas
        for key, command in {"o": self.open_file, "s": self.save_current, "w": self.close_image,
                             "q": self.quit_app, "z": self.undo, "y": self.redo}.items():
            ignore_text_input = key in ("z", "y")
            bind(f"<Control-{key}>", command, ignore_text_input)
            bind(f"<Control-{key.upper()}>", command, ignore_text_input)
        for key in "zZ":
            bind(f"<Control-Shift-{key}>", self.redo, ignore_text_input=True)
        # Roda do mouse (Windows/macOS usam <MouseWheel>, Linux usa Button-4/5)
        self.bind_all("<MouseWheel>", lambda e: self.scroll(e, -1 if e.delta > 0 else 1))
        self.bind_all("<Button-4>", lambda e: self.scroll(e, -1))
        self.bind_all("<Button-5>", lambda e: self.scroll(e, 1))
        bind("<Control-Return>", self.apply)
        bind("<F2>", self.zoom_input)
        bind("<F3>", self.zoom_output)
        bind("<F1>", self.show_shortcuts)
        bind("<Escape>", self.leave_step)

    def scroll(self, event, step: int):
        """Rola o ScrollFrame sob o ponteiro, se houver (não atrapalha listas e sliders)."""
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return
        while widget is not None and not isinstance(widget, ScrollFrame):
            widget = widget.master
        if widget is not None:
            widget.canvas.yview_scroll(step, "units")

    def show_shortcuts(self):
        messagebox.showinfo("Atalhos de teclado", "\n".join((
            "Ctrl+O: abrir imagem", "Ctrl+S: salvar imagem atual", "Ctrl+W: fechar imagem",
            "Ctrl+Z: desfazer", "Ctrl+Y ou Ctrl+Shift+Z: refazer",
            "Ctrl+Enter: aplicar processo", "Esc: voltar da revisão de um passo",
            "F2 ou clique na imagem: ampliar entrada", "F3 ou clique na prévia: ampliar prévia",
            "Na janela ampliada: roda ou +/- dá zoom, arrastar move, 0 ajusta, 1 = 100%, Esc fecha",
            "F1: esta ajuda", "Ctrl+Q: sair")))

    def show_about(self):
        messagebox.showinfo(f"Sobre o {APP_NAME}",
                            f"{APP_NAME}\n\nProcessamento digital de imagens.\n"
                            "Projeto da disciplina Introdução ao Processamento Digital "
                            "de Imagens (UFPB, CI, DSC).")

    # --- Visualização ampliada ---------------------------------------

    def open_viewer(self, key: str, title: str, image: np.ndarray):
        """Abre (ou traz para a frente) a janela ao vivo da entrada ou da prévia."""
        viewer = self.viewers.get(key)
        if viewer is not None and viewer.winfo_exists():
            viewer.set_image(image)
            viewer.lift()
            viewer.focus_set()
        else:
            self.viewers[key] = ImageViewer(self, title, image)

    def update_viewer(self, key: str, image: np.ndarray):
        viewer = self.viewers.get(key)
        if viewer is not None and viewer.winfo_exists():
            viewer.set_image(image)

    def close_viewers(self):
        for widget in self.winfo_children():
            if isinstance(widget, ImageViewer):
                widget.destroy()
        self.viewers = {}

    def zoom_input(self):
        if self.screen == "menu":
            self.open_viewer("input", "Entrada atual", self.image)

    def zoom_output(self):
        if self.screen == "menu" and self.can_apply:
            self.open_viewer("output", "Prévia", self.preview_result.image)

    def make_clickable(self, label, command):
        label.configure(cursor="hand2")
        label.bind("<Button-1>", lambda _event: command())
        Tooltip(label, "Clique para ampliar")

    def leave_step(self):
        if self.screen == "step":
            self.screen = "menu"
            self.step_screen.destroy()    # a tela de processos continua montada embaixo
            self.step_screen = None
            self.refresh_window()

    # --- Título, barra de status e alterações não salvas -------------

    @property
    def unsaved(self) -> bool:
        return bool(self.history) and not any(self.working is s for s in self.saved)

    @property
    def can_apply(self) -> bool:
        return self.preview_result is not None and self.preview_result.image is not None

    def notify(self, text: str):
        self.message.configure(text=text)

    def report_callback_exception(self, exc, value, tb):
        message = str(value).strip() or exc.__name__
        if hasattr(self, "message"):
            self.notify(f"Erro inesperado: {message}")
        messagebox.showerror("Erro inesperado", message)

    def refresh_window(self):
        """Atualiza o título (* = alterações não salvas) e os dados no rodapé."""
        if self.original is None:
            self.title(APP_NAME)
            self.image_info.configure(text="")
            return
        mark = "*" if self.unsaved else ""
        self.title(f"{mark}{os.path.basename(self.path)} - {APP_NAME}")
        h, w = self.working.shape[:2]
        kind = "cinza" if self.is_gray else "colorida"
        self.image_info.configure(text=f"{w} x {h} px  |  {kind}  |  passos: {len(self.history)}")

    def confirm_discard(self) -> bool:
        """Pergunta se deve salvar antes de descartar. False = o usuário cancelou."""
        if not self.unsaved:
            return True
        answer = messagebox.askyesnocancel("Alterações não salvas",
                                           "Deseja salvar a imagem atual antes de continuar?")
        if answer is None:
            return False
        return self.save_current() if answer else True

    def quit_app(self):
        if self.confirm_discard():
            self.cancel_preview()
            if self.histogram_poll_job is not None:
                self.after_cancel(self.histogram_poll_job)
                self.histogram_poll_job = None
            if self.histogram_future is not None:
                self.histogram_future.cancel()
            self.histogram_executor.shutdown(wait=False, cancel_futures=True)
            self.destroy()

    def close_image(self):
        if self.original is None or not self.confirm_discard():
            return
        self.path = self.original = self.working = self.process = None
        self.preview_key = self.preview_result = None
        self.history, self.redo_stack, self.saved, self.param_vars = [], [], [], {}
        self.close_viewers()
        self.convert_var.set(False)
        self.process_var.set("")
        self.show_start()

    # Imagem efetivamente usada nos processos (convertida, se marcado)
    @property
    def image(self) -> np.ndarray:
        return to_gray(self.working) if self.convert_var.get() else self.working

    @property
    def is_gray(self) -> bool:
        return self.image.ndim == 2

    def cancel_preview(self):
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
            self.preview_job = None

    def new_screen(self):
        """Começa uma tela nova, ainda invisível. A atual continua aparecendo até show_screen."""
        self.cancel_preview()
        self.container = Frame(self.host, style="Workspace")

    def show_screen(self):
        """Mostra a tela nova já pronta: monta atrás da antiga e só então remove a antiga."""
        self.reveal(self.container)
        for widget in self.host.winfo_children():
            if widget is not self.container:
                widget.destroy()
        self.step_screen = None

    def reveal(self, screen):
        screen.place(relwidth=1, relheight=1)
        screen.lower()                # atrás da tela atual
        self.update_idletasks()       # calcula o layout e desenha, ainda coberta

    def panel(self, parent, title):
        """Painel lateral: faixa com o título e corpo. Devolve (painel, corpo)."""
        box = Frame(parent)
        header = Frame(box, style="Header")
        header.pack(fill="x")
        Label(header, text=title, padx=14, pady=6).pack(side="left")
        body = Frame(box, padding=10)
        body.pack(fill="both", expand=True)
        return box, body

    def document_tab(self, parent, title, close_command, tip):
        """Barra com a aba do documento aberto e o botão de fechar."""
        bar = Frame(parent, style="Header")
        bar.pack(fill="x")
        Label(bar, text=title, padx=14, pady=6).pack(side="left", fill="y")
        close = ttk.Button(bar, text="×", style="Tab.TButton", command=close_command)
        close.pack(side="left", fill="y")
        Tooltip(close, tip)
        return bar

    @staticmethod
    def stick_below(label, widget):
        """Mantém `widget` logo abaixo da imagem do `label`, qualquer que seja o tamanho dela."""
        def follow(event):
            widget.place(x=0, y=event.height + 6)
        label.bind("<Configure>", follow)
        widget.place(x=0, y=MAIN_SIZE + 6)

    def image_panel(self, parent, title, image, size):
        frame = Frame(parent, padding=6, style="Workspace")
        Label(frame, text=title, style="Workspace").pack(anchor="w", pady=(0, 4))
        label = Label(frame, style="Workspace")
        set_photo(label, image, size)
        self.make_clickable(label, lambda: ImageViewer(self, title, image))
        label.pack(anchor="w")
        return frame

    # --- Tela 1: início ---------------------------------------------

    def show_start(self):
        self.new_screen()
        self.screen = "start"
        self.refresh_window()
        self.notify("Abra uma imagem para começar (Ctrl+O).")
        box = Frame(self.container, style="Workspace")
        box.place(relx=0.5, rely=0.45, anchor="center")
        Label(box, text="PixelLab", style="WorkspaceTitle").pack(pady=(0, PAD_S))
        Label(box, text="Laboratório de Processamento Digital de Imagens",
              style="Workspace").pack(pady=(0, PAD_L))
        Label(box, text="Nenhuma imagem aberta", style="Workspace").pack(pady=(0, PAD_M))
        ttk.Button(box, text="Abrir imagem...", style="Accent.TButton",
                   command=self.open_file).pack()
        Label(box, text="Formatos aceitos: PNG, JPG, WebP", style="Workspace").pack(
            pady=(PAD_L, PAD_S))
        Label(box, text="Atalho: Ctrl+O", style="Workspace").pack(pady=(0, PAD_S))
        self.show_screen()

    def open_file(self):
        if not self.confirm_discard():
            return
        path = filedialog.askopenfilename(title="Abrir imagem", filetypes=[
            ("Imagens", "*.png *.jpg *.jpeg *.webp"),
            ("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("WebP", "*.webp"),
        ])
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> bool:
        try:
            image = load_image(path)
        except ValueError as e:
            messagebox.showerror("Erro", str(e))
            return False

        self.close_viewers()
        self.path = path
        self.original = self.working = image
        self.history, self.redo_stack, self.saved = [], [], []
        self.convert_var.set(False)
        self.process = None
        self.show_menu()
        self.notify(f"Imagem aberta: {path}")
        return True

    # --- Tela 2: processos ------------------------------------------

    def show_menu(self):
        self.new_screen()
        self.screen = "menu"
        self.main_size = MIN_MAIN_SIZE

        # Painéis laterais e, no meio, o documento. Os vãos entre eles mostram a cor Gap.
        body = Frame(self.container, style="Gap")
        body.pack(fill="both", expand=True)
        left_box, left = self.panel(body, "Processos")
        left_box.pack(side="left", fill="y", padx=(0, 1))
        right = Frame(body, style="Gap")
        right.pack(side="right", fill="y", padx=(1, 0))
        params_box, params_body = self.panel(right, "Parâmetros")
        params_box.pack(fill="x", pady=(0, 1))
        history_panel, history_box = self.panel(right, "Histórico")
        history_panel.pack(fill="both", expand=True)
        center = Frame(body, style="Workspace")
        center.pack(side="left", fill="both", expand=True)
        self.center = center
        self.document_tab(center, os.path.basename(self.path), self.close_image,
                          "Fechar imagem (Ctrl+W)")

        # Informações da imagem de entrada e conversão
        self.size_label = Label(left)
        self.size_label.pack(anchor="w")
        self.gray_label = Label(left)
        self.gray_label.pack(anchor="w")
        self.gray_check = ttk.Checkbutton(left, text="Converter para escala de cinza",
                                          variable=self.convert_var, command=self.refresh_menu)
        self.gray_check.pack(anchor="w", pady=6)

        # Flor decorativa, reservada embaixo da lista de processos
        self.process_left = left
        self.flower_label = None
        try:
            flower = tk.PhotoImage(file=FLOWER_PATH)
            self.flower_label = Label(left, image=flower)
            self.flower_label.image = flower
            self.flower_label.pack(side="bottom", pady=(8, 0))
        except tk.TclError:
            pass   # sem a imagem, o menu funciona normalmente
        left.bind("<Configure>", self.update_flower_visibility, add="+")

        # Lista de processos
        filters = Frame(left)
        filters.pack(fill="x", pady=(4, 8))
        Label(filters, text="Categoria").pack(side="left", padx=(0, 6))
        self.category_box = ttk.Combobox(filters, textvariable=self.category_var, state="readonly")
        self.category_box.pack(side="left", fill="x", expand=True)
        self.category_box.bind("<<ComboboxSelected>>", self.on_category)
        # A roda do mouse trocaria a categoria sem querer
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.category_box.bind(event, lambda _event: "break")

        list_box = Frame(left)
        list_box.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(list_box, width=29, exportselection=False, activestyle="none")
        list_scroll = ttk.Scrollbar(list_box, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=list_scroll.set)
        list_scroll.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)
        # Caixa de tamanho fixo: trocar de processo não move nada na barra lateral
        desc_box = Frame(left)
        desc_box.pack(side="bottom", fill="x", padx=6, pady=(4, 0))
        desc_box.pack_propagate(False)
        self.description_label = Label(desc_box, text="", style="Muted",
                                       wraplength=DESC_WRAP, justify="left")
        self.description_label.configure(anchor="nw")
        self.description_label.pack(fill="both", expand=True)
        # Altura = a da maior descrição entre todos os processos (nunca corta o texto)
        tallest = 0
        for process in PROCESSES:
            self.description_label.configure(text=process.description)
            self.update_idletasks()
            tallest = max(tallest, self.description_label.winfo_reqheight())
        self.description_label.configure(text="")
        desc_box.configure(height=tallest)

        # Parâmetros: a caixa tem altura FIXA, calculada para o processo com mais parâmetros,
        # então o que fica embaixo (botões e histórico) nunca muda de posição.
        self.params_frame = Frame(params_body, width=PARAMS_WIDTH,
                                      height=self.params_box_height())
        self.params_frame.pack(fill="x")
        self.params_frame.pack_propagate(False)
        actions = Frame(params_body)
        actions.pack(fill="x", pady=(8, 0))
        self.apply_button = ttk.Button(actions, text="Aplicar", style="Accent.TButton",
                                       command=self.apply)
        self.apply_button.pack(side="right")
        self.apply_tooltip = Tooltip(self.apply_button, "Aplicar o processo à imagem (Ctrl+Enter)")
        self.restore_button = ttk.Button(actions, text="Restaurar", command=self.restore_params)
        self.restore_button.pack(side="right", padx=6)
        Tooltip(self.restore_button, "Voltar aos valores padrão deste processo")

        self.status = Label(center, style="WorkspaceError")   # erros da prévia
        self.status.pack(side="bottom", fill="x", padx=12, pady=4)
        view = ScrollFrame(center)
        view.pack(fill="both", expand=True)
        # "Carregando filtro..." sobre a área das imagens enquanto a prévia é calculada
        self.runner = BackgroundRunner(LoadingOverlay(view))
        self.pending_key = None
        self.preview_waiters = []
        main = Frame(view.inner, style="Workspace", padding=3)
        main.pack(anchor="nw")

        self.original_panel = Frame(main, padding=3, style="Workspace")
        self.original_panel.grid(row=0, column=0, sticky="n")
        head = fixed_frame(self.original_panel, MAIN_SIZE, HEAD_HEIGHT)
        head.pack(anchor="w")
        Label(head, text="Imagem original", style="Workspace").pack(anchor="w")
        slot = fixed_frame(self.original_panel, MAIN_SIZE, SLOT_HEIGHT)
        slot.pack(anchor="w")
        self.original_label = Label(slot, style="Workspace")
        set_photo(self.original_label, self.original, self.main_size)
        self.original_label.place(relx=0, rely=0, anchor="nw")
        self.make_clickable(
            self.original_label,
            lambda: ImageViewer(self, "Imagem original", self.original),
        )

        self.input_panel = Frame(main, padding=3, style="Workspace")   # entrada atual
        self.input_panel.grid(row=0, column=1, sticky="n")
        head = fixed_frame(self.input_panel, MAIN_SIZE, HEAD_HEIGHT)
        head.pack(anchor="w")
        self.preview_title = Label(head, style="Workspace")
        self.preview_title.pack(anchor="w")
        slot = fixed_frame(self.input_panel, MAIN_SIZE, SLOT_HEIGHT)
        slot.pack(anchor="w")
        self.preview = Label(slot, style="Workspace")
        self.preview.place(relx=0, rely=0, anchor="nw")
        self.make_clickable(self.preview, self.zoom_input)
        zoom_in = ttk.Button(slot, text="Ampliar", style="Workspace.TButton",
                             command=self.zoom_input)
        self.stick_below(self.preview, zoom_in)

        self.out_panel = Frame(main, padding=3, style="Workspace")     # prévia
        self.out_panel.grid(row=0, column=2, sticky="n", padx=6)
        head = fixed_frame(self.out_panel, MAIN_SIZE, HEAD_HEIGHT)
        head.pack(anchor="w")
        self.out_title = Label(head, style="Workspace")
        self.out_title.pack(anchor="w", pady=(0, 2))
        self.out_params = Label(head, style="WorkspaceMutedSmall", justify="left")
        self.out_params.pack(anchor="w", fill="x")
        slot = fixed_frame(self.out_panel, MAIN_SIZE, SLOT_HEIGHT)
        slot.pack(anchor="w")
        self.out_label = Label(slot, style="Workspace", wraplength=MAIN_SIZE - 20, justify="center")
        self.out_label.place(relx=0, rely=0, anchor="nw")
        self.make_clickable(self.out_label, self.zoom_output)
        out_buttons = Frame(slot, style="Workspace")
        self.stick_below(self.out_label, out_buttons)
        ttk.Button(out_buttons, text="Ampliar", style="Workspace.TButton",
                   command=self.zoom_output).pack(side="left")
        ttk.Button(out_buttons, text="Salvar prévia...", style="Workspace.TButton",
                   command=self.save_preview).pack(side="left", padx=(6, 0))

        # Imagens acessórias, histogramas e métricas ficam embaixo
        self.histogram_frame = Frame(view.inner, style="Workspace", padding=6)
        Label(self.histogram_frame, text="Histogramas da entrada e da prévia",
              style="WorkspaceTitle").pack(anchor="w", padx=10, pady=(8, 0))
        histogram_row = Frame(self.histogram_frame, style="Workspace")
        histogram_row.pack(anchor="w")
        histogram_panels = []
        for title in ("Entrada atual", "Prévia"):
            panel = Frame(histogram_row, padding=6, style="Workspace")
            panel.pack(side="left", padx=10)
            Label(panel, text=title, style="Workspace").pack(anchor="w")
            label = Label(panel, style="Workspace")
            label.pack(anchor="w")
            histogram_panels.append(label)
        self.histogram_input_label, self.histogram_preview_label = histogram_panels
        if not self.histograms_var.get():
            self.histogram_frame.pack_forget()
        self.extras = Frame(view.inner, style="Workspace")
        self.extras.pack(anchor="nw", fill="x")
        self.outputs = None

        # Histórico
        steps = Frame(history_box)
        steps.pack(fill="both", expand=True)
        self.history_list = tk.Listbox(steps, width=30, exportselection=False,
                                       activestyle="none")
        scroll_y = ttk.Scrollbar(steps, orient="vertical", command=self.history_list.yview)
        scroll_x = ttk.Scrollbar(steps, orient="horizontal", command=self.history_list.xview)
        self.history_list.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        scroll_y.pack(side="right", fill="y")
        scroll_x.pack(side="bottom", fill="x")
        self.history_list.pack(side="left", fill="both", expand=True)
        self.history_list.bind("<Double-Button-1>", self.view_step)
        Label(history_box, text="Duplo clique para rever um passo",
                  style="Muted").pack(anchor="w", pady=(4, 0))
        buttons = Frame(history_box)
        buttons.pack(fill="x", pady=(8, 0))
        self.undo_button = ttk.Button(buttons, text="Desfazer", command=self.undo)
        self.undo_button.pack(side="left")
        Tooltip(self.undo_button, "Desfazer o último passo (Ctrl+Z)")
        self.redo_button = ttk.Button(buttons, text="Refazer", command=self.redo)
        self.redo_button.pack(side="left", padx=(6, 0))
        Tooltip(self.redo_button, "Refazer o passo desfeito (Ctrl+Y)")
        self.reset_button = ttk.Button(buttons, text="Reiniciar", command=self.reset)
        self.reset_button.pack(side="left", padx=6)
        Tooltip(self.reset_button, "Descartar os passos e voltar à imagem original")
        self.params_process = None   # a caixa de parâmetros foi recriada vazia
        self.update_menu()
        self.show_screen()

    def update_menu(self):
        """Atualiza a tela depois que a entrada ou o histórico mudam, sem recriá-la (não pisca)."""
        h, w = self.working.shape[:2]
        gray = self.working.ndim == 2
        self.size_label.configure(text=f"Tamanho: {w} x {h} px")
        self.gray_label.configure(text=f"Escala de cinza: {'sim' if gray else 'não'}")
        self.gray_check.state(["disabled"] if gray else ["!disabled"])
        self.refresh_history()
        self.refresh_menu()

    def params_box_height(self) -> int:
        """Altura da caixa de parâmetros: cabe o maior número de parâmetros de qualquer processo."""
        label = Label(self.container, text="A")
        entry = ttk.Entry(self.container, style="Numeric.TEntry")
        scale = ttk.Scale(self.container)
        checkbox = ttk.Checkbutton(self.container)
        choice = ttk.Combobox(self.container)
        label_height = label.winfo_reqheight()
        entry_height = entry.winfo_reqheight()
        scale_height = scale.winfo_reqheight()
        checkbox_height = checkbox.winfo_reqheight()
        choice_height = choice.winfo_reqheight()
        for widget in (label, entry, scale, checkbox, choice):
            widget.destroy()

        heights = []
        for process in PROCESSES:
            height = 0
            for param in process.params:
                if param.kind in ("int", "float"):
                    height += max(label_height, entry_height) + scale_height + 2 * PARAM_PAD
                elif param.kind == "bool":
                    height += checkbox_height + 2 * PARAM_PAD
                elif param.kind == "choice":
                    height += max(label_height, choice_height) + 2 * PARAM_PAD
            heights.append(height)
        return max(heights, default=0) + 8

    def refresh_menu(self):
        """Atualiza prévia e lista (chamado também ao marcar/desmarcar a conversão)."""
        self.preview_key = None   # a entrada mudou: a prévia em cache não vale mais
        self.pending_key = None   # e a que estava sendo calculada também (usou a entrada antiga)
        n = len(self.history)
        converted = self.convert_var.get()
        if n:
            title = f"Entrada atual (após {n} passo{'s' if n > 1 else ''})"
            if converted:
                title += " (em cinza)"
        elif converted:
            title = "Entrada atual (em cinza)"
        else:
            title = "Entrada atual"
        self.preview_title.configure(text=title)
        if n > 0 or converted:
            self.input_panel.grid()
        else:
            self.input_panel.grid_remove()
        self.update_idletasks()
        input_visible = self.input_panel.winfo_ismapped()
        self.out_panel.grid_configure(column=2 if input_visible else 1)
        photo = to_photo(self.image, self.main_size)
        self.preview.configure(image=photo)
        self.preview.image = photo
        self.update_viewer("input", self.image)
        self.refresh_histogram_display()

        self.category_box.configure(values=(ALL, *CATEGORIES))
        chosen = self.category_var.get()
        self.listed_processes = [p for p in PROCESSES
                                 if chosen == ALL or p.category == chosen]
        self.available = [p for p in self.listed_processes if p.available_for(self.is_gray)]
        names = tuple(p.name for p in self.listed_processes)
        if self.listbox.get(0, "end") != names:   # lista igual: mantém a rolagem
            self.listbox.delete(0, "end")
            self.listbox.insert("end", *names)
        for i, process in enumerate(self.listed_processes):
            self.listbox.itemconfig(
                i, foreground=theme.TEXT if process.available_for(self.is_gray) else theme.DISABLED)
        self.listbox.selection_clear(0, "end")

        if self.process in self.listed_processes and self.process in self.available:
            i = self.listed_processes.index(self.process)
            self.listbox.selection_set(i)
            self.listbox.see(i)
        else:
            self.process = None
        self.build_params()
        self.refresh_window()

    def on_category(self, _event):
        self.category_box.selection_clear()   # tira o destaque azul do texto
        self.refresh_menu()

    def choose_process(self, process: Process):
        """Seleciona um processo pela barra de menus."""
        if self.category_var.get() not in (ALL, process.category):
            self.category_var.set(process.category)
        self.process = process
        self.refresh_menu()

    def restore_params(self):
        if self.screen == "menu" and self.process is not None:
            for p, var in self.param_vars.values():
                var.set(p.default)
            self.update_preview()
            self.notify("Parâmetros restaurados para os valores padrão.")

    def on_select(self, _event):
        selection = self.listbox.curselection()
        if selection:
            process = self.listed_processes[selection[0]]
            reason = unavailable_reason(process, self.is_gray)
            if reason is not None:
                self.listbox.selection_clear(0, "end")
                if self.process in self.available:
                    self.listbox.selection_set(self.listed_processes.index(self.process))
                self.notify(f"{process.name}: {reason}.")
                return
            self.process = process
            self.build_params()

    def build_params(self):
        if hasattr(self, "description_label"):
            self.description_label.configure(
                text=self.process.description if self.process is not None else "")
        if self.process is not None and self.process is self.params_process:
            self.refresh_preview_heading()
            self.update_preview()   # mesmo processo: mantém os controles
            return
        self.params_process = self.process
        for widget in self.params_frame.winfo_children():
            widget.destroy()
        self.param_vars = {}
        self.process_var.set(self.process.name if self.process else "")
        has_params = self.process is not None and self.process.params
        self.restore_button.state(["!disabled"] if has_params else ["disabled"])

        if self.process is None:
            Label(self.params_frame, text="Selecione um processo na lista.").pack(anchor="w")
            self.refresh_preview_heading()
            self.update_preview()
            return

        if not self.process.params:
            Label(self.params_frame, text="Este processo não tem parâmetros.").pack(anchor="w")
            self.refresh_preview_heading()
            self.update_preview()
            return

        saved = self.last_values.get(self.process.name, {})
        for p in self.process.params:
            value = saved.get(p.name, p.default)
            row = Frame(self.params_frame)
            row.pack(fill="x", pady=PARAM_PAD)

            if p.kind in ("int", "float"):
                var = tk.DoubleVar(value=value)
                number_var = tk.StringVar(value=f"{float(value):g}")
                top = Frame(row)
                top.pack(fill="x")
                Label(top, text=p.label).pack(side="left")
                number = ttk.Entry(top, textvariable=number_var, width=8, justify="right",
                                   style="Numeric.TEntry")
                number.pack(side="right")
                var.trace_add(
                    "write",
                    lambda *_args, source=var, target=number_var:
                    target.set(f"{source.get():g}"),
                )
                number.bind("<KeyPress-Return>", lambda event, p=p, var=var, field=number_var:
                            self.commit_numeric(p, var, field, event))
                number.bind("<FocusOut>", lambda event, p=p, var=var, field=number_var:
                            self.commit_numeric(p, var, field, event))
                Slider(row, p, var).pack(fill="x")
            elif p.kind == "bool":
                var = tk.BooleanVar(value=value)
                ttk.Checkbutton(row, text=p.label, variable=var).pack(side="left")
            elif p.kind == "choice":
                var = tk.StringVar(value=value)
                Label(row, text=p.label).pack(side="left")
                ttk.Combobox(row, textvariable=var, values=p.choices,
                             state="readonly").pack(side="right")
            else:
                raise ValueError(f"Tipo de parâmetro desconhecido: {p.kind}")

            var.trace_add("write", self.schedule_preview)   # ajuste -> prévia
            self.param_vars[p.name] = (p, var)

        self.refresh_preview_heading()
        self.update_preview()

    def refresh_preview_heading(self):
        if not hasattr(self, "out_title"):
            return
        if self.process is None:
            title, values_text = "Prévia", ""
        else:
            title = f"Prévia: {self.process.name}"
            values_text = describe_values(self.process, self.get_values())
        self.out_title.configure(text=title, wraplength=0)   # uma linha só (o excesso é cortado)
        self.out_params.configure(text=values_text, wraplength=MAIN_SIZE)

    def update_flower_visibility(self, _event=None):
        if self.flower_label is None:
            return
        fits = self.process_left.winfo_height() >= 580
        if fits and not self.flower_label.winfo_manager():
            self.flower_label.pack(side="bottom", pady=(8, 0), before=self.size_label)
        elif not fits and self.flower_label.winfo_manager():
            self.flower_label.pack_forget()

    def commit_numeric(self, param, var, field, event=None):
        """Valida, limita e ajusta o valor digitado ao passo do parâmetro."""
        value = snap_to_step(field.get(), param, var.get())
        var.set(value)
        field.set(f"{value:g}")
        return "break" if event is not None and getattr(event, "keysym", None) == "Return" else None

    def get_values(self) -> dict:
        values = {}
        for name, (p, var) in self.param_vars.items():
            value = var.get()
            values[name] = int(round(value)) if p.kind == "int" else value
        return values

    # --- Prévia ------------------------------------------------------

    def schedule_preview(self, *_):
        """Recalcula a prévia um instante depois do último ajuste (evita travar ao arrastar)."""
        self.refresh_preview_heading()
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
        self.preview_job = self.after(PREVIEW_DELAY, self.update_preview)

    def update_preview(self, then=None):
        """
        Mostra a prévia do processo atual. Se ainda não foi calculada, o cálculo roda em
        segundo plano, com a tela de carregamento. `then` é chamado quando a prévia estiver pronta.
        """
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
            self.preview_job = None

        if self.process is None:
            self.preview_key = self.preview_result = self.pending_key = None
            self.preview_waiters = []
            self.runner.cancel()
            self.show_preview(None, "")
            return

        values = self.get_values()
        self.last_values[self.process.name] = values
        key = (self.process.name, tuple(values.items()))
        if key == self.preview_key:                  # nada mudou: reaproveita
            self.pending_key = None                  # descarta um cálculo antigo, se houver
            self.preview_waiters = []
            self.runner.cancel()
            self.show_preview(self.preview_result, "")
            if then is not None:
                then()
            return
        if key == self.pending_key:                  # já está sendo calculada: só espera
            if then is not None:
                self.preview_waiters.append(then)
            return

        self.pending_key = key
        self.preview_waiters = [then] if then is not None else []
        process, image = self.process, self.image    # lidos aqui: o Tk só pode ser usado nesta thread
        self.runner.submit(lambda: process.apply(image, **values),
                           on_done=lambda result: self.preview_ready(key, result),
                           on_error=self.preview_failed)

    def preview_ready(self, key, result: ProcessResult):
        if key != self.pending_key:
            return
        self.pending_key = None
        self.preview_key, self.preview_result = key, result
        self.show_preview(result, "")
        waiters, self.preview_waiters = self.preview_waiters, []
        for waiter in waiters:
            waiter()

    def preview_failed(self, error: Exception):
        self.pending_key = None
        self.preview_waiters = []
        self.preview_key = self.preview_result = None
        if isinstance(error, ValueError):
            detail = str(error).strip().splitlines()[0]
            message = f"Não foi possível gerar a prévia: {detail}"
        elif isinstance(error, cv2.error):
            message = "Não foi possível gerar a prévia. Verifique os parâmetros para esta imagem."
        else:
            message = "Não foi possível gerar a prévia. Confira os parâmetros e tente novamente."
        self.show_preview(None, message)

    def show_preview(self, result: ProcessResult | None, error: str):
        self.refresh_preview_heading()
        self.status.configure(text=error)
        has_image = result is not None and result.image is not None
        if has_image:
            photo = to_photo(result.image, self.main_size)
            self.out_label.configure(image=photo, text="")
            self.out_label.image = photo
            self.update_viewer("output", result.image)
            self.out_panel.grid()
        else:
            self.out_panel.grid()
            placeholder = ("Selecione um processo para ver a prévia."
                           if self.process is None else
                           "Este processo não gera prévia principal.")
            self.out_label.configure(image="", text=placeholder)
            self.out_label.image = None
            viewer = self.viewers.pop("output", None)   # não há prévia: fecha a ampliação
            if viewer is not None and viewer.winfo_exists():
                viewer.destroy()
        # Decomposições não têm saída principal: usam o Aplicar de cada acessória
        self.apply_button.state(["!disabled"] if has_image else ["disabled"])
        if has_image:
            tooltip_text = "Aplicar o processo à imagem (Ctrl+Enter)"
        elif error:
            tooltip_text = "A prévia falhou; corrija o problema antes de aplicar."
        elif result is not None and self.process is not None:
            tooltip_text = (
                "Este processo não gera imagem principal; use o Aplicar de cada imagem abaixo")
        else:
            tooltip_text = "Selecione um processo para gerar uma imagem principal."
        self.apply_tooltip.text = tooltip_text

        prefix = self.process.name.replace(" ", "_") if self.process else ""
        if result is not None and self.outputs is not None and self.outputs.update_result(result, prefix):
            self.refresh_histogram_display()
            return                    # mesma estrutura: atualizou no lugar, sem recriar
        old, self.outputs = self.outputs, None
        if result is not None:
            self.outputs = OutputView(self, self.extras, result, prefix, self.apply_accessory)
        if old is not None:
            old.destroy()
        if self.outputs is not None:
            self.outputs.pack(anchor="w", fill="x")
        else:
            self.extras.configure(height=1)   # sem filhos, o Frame não encolhe sozinho
        self.refresh_histogram_display()

    def toggle_histograms(self):
        if self.screen == "menu":
            self.refresh_histogram_display()

    def refresh_histogram_display(self):
        if self.screen != "menu" or not hasattr(self, "histogram_frame"):
            return
        self.histogram_generation += 1
        generation = self.histogram_generation
        if self.histogram_poll_job is not None:
            self.after_cancel(self.histogram_poll_job)
            self.histogram_poll_job = None
        if not self.histograms_var.get():
            if self.histogram_future is not None:
                self.histogram_future.cancel()
                self.histogram_future = None
            self.current_histograms = None
            self.histogram_frame.pack_forget()
            return

        self.histogram_frame.pack(before=self.extras, anchor="nw", fill="x")
        self.current_histograms = None
        image = self.image
        output = (self.preview_result.image if self.preview_result is not None
                  and self.preview_result.image is not None else None)
        future = self.histogram_executor.submit(
            lambda: (channel_histograms(image),
                     channel_histograms(output) if output is not None else None))
        self.histogram_future = future
        self.poll_histograms(generation, future)

    def poll_histograms(self, generation: int, future: Future):
        if generation != self.histogram_generation or self.screen != "menu":
            return
        if not future.done():
            self.histogram_poll_job = self.after(20, self.poll_histograms, generation, future)
            return
        self.histogram_poll_job = None
        try:
            input_hist, preview_hist = future.result()
        except Exception:
            return
        self.current_histograms = (input_hist, preview_hist)
        self.display_histograms(input_hist, preview_hist)

    def display_histograms(self, input_hist, preview_hist):
        chart_width = min(512, max(160, (self.center.winfo_width() - 100) // 2))
        def display(label, histograms):
            if histograms is None:
                label.configure(image="", text="Sem prévia")
                label.image = None
                return
            chart = (histogram_image(histograms[0], width=chart_width) if len(histograms) == 1
                     else channel_histogram_image(histograms, width=chart_width))
            photo = to_photo(chart, chart_width)
            label.configure(image=photo, text="")
            label.image = photo

        display(self.histogram_input_label, input_hist)
        display(self.histogram_preview_label, preview_hist)

    def apply(self):
        """Confirma a prévia atual: ela entra na pilha e vira a entrada do próximo processo."""
        if self.screen != "menu" or self.process is None:
            return
        # Garante prévia em dia: reaproveita o cache ou espera o cálculo que está em andamento
        self.update_preview(then=self.commit_preview)

    def commit_preview(self):
        result = self.preview_result
        if result is None or result.image is None:
            return
        self.commit_result(result)

    def apply_accessory(self, name: str):
        """Aplica uma imagem acessória (ex.: um canal da decomposição) como novo passo."""
        def commit():
            result = self.preview_result
            if result is None or name not in result.images:
                return
            # O passo guarda a acessória escolhida como saída principal
            self.commit_result(replace(result, image=result.images[name]), output=name)

        self.update_preview(then=commit)

    def commit_result(self, result: ProcessResult, output: str = ""):
        step = Step(self.process, self.get_values(), result, self.image,
                    prev_working=self.working, prev_convert=self.convert_var.get(),
                    output=output)
        self.commit(step)

    # --- Histórico ---------------------------------------------------

    def refresh_history(self):
        self.history_list.delete(0, "end")
        for i, step in enumerate(self.history, 1):
            params_text = describe_values(step.process, step.values) if step.values else ""
            self.history_list.insert("end", history_label(i, step.name, params_text))
        state = ["!disabled"] if self.history else ["disabled"]
        self.undo_button.state(state)
        self.redo_button.state(["!disabled"] if self.redo_stack else ["disabled"])
        self.history_list.see("end")
        self.reset_button.state(state)

    def commit(self, step: Step):
        """Confirma o passo: o resultado vira a entrada do próximo processo."""
        self.redo_stack = []          # um passo novo invalida o refazer
        self.push_step(step)
        self.notify(f"Aplicado: {step.name}")

    def push_step(self, step: Step):
        self.history.append(step)
        self.working = step.result.image
        self.convert_var.set(False)   # o resultado já é a nova base
        self.update_menu()

    def undo(self):
        if self.screen != "menu" or not self.history:
            return
        step = self.history.pop()
        self.redo_stack.append(step)
        self.working = step.prev_working
        self.convert_var.set(step.prev_convert)
        self.update_menu()
        self.notify(f"Desfeito: {step.name}")

    def redo(self):
        if self.screen != "menu" or not self.redo_stack:
            return
        step = self.redo_stack.pop()
        self.push_step(step)
        self.notify(f"Refeito: {step.name}")

    def reset(self):
        if self.screen != "menu" or not self.history:
            return
        if not messagebox.askyesno("Reiniciar", "Descartar todo o histórico e voltar à imagem original?"):
            return
        self.history, self.redo_stack = [], []
        self.working = self.original
        self.convert_var.set(False)
        self.update_menu()
        self.notify("Histórico descartado.")

    def view_step(self, _event):
        selection = self.history_list.curselection()
        if selection:
            self.show_result(self.history[selection[0]])

    # --- Tela 3: revisão de um passo --------------------------------

    def show_result(self, step: Step):
        """Visualização de um passo que já está no histórico."""
        self.screen = "step"
        screen = Frame(self.host, style="Workspace")
        result = step.result
        title = f"{step.name} (passo {self.history.index(step) + 1})"
        bar = self.document_tab(screen, title, self.leave_step, "Voltar (Esc)")
        actions = Frame(bar, style="Header", padding=(6, 3))
        actions.pack(side="right")
        ttk.Button(actions, text="Voltar", command=self.leave_step).pack(side="left", padx=6)
        save = ttk.Button(actions, text="Salvar resultado...",
                          command=lambda: self.save_as(result.image, "resultado"))
        save.pack(side="left")
        if result.image is None:
            save.state(["disabled"])

        if step.values:
            Label(bar, text=describe_values(step.process, step.values),
                      style="Header").pack(side="left", padx=12)

        content = ScrollFrame(screen)
        content.pack(fill="both", expand=True)
        inner = content.inner

        # Entrada x resultado
        main = Frame(inner, style="Workspace", padding=6)
        main.pack(anchor="w")
        source_title = "Entrada (em cinza)" if step.prev_convert else "Entrada"
        self.image_panel(main, source_title, step.source, MAIN_SIZE).pack(side="left", padx=10)
        if result.image is not None:
            self.image_panel(main, "Filtrada", result.image, MAIN_SIZE).pack(side="left", padx=10)

        OutputView(self, inner, result, step.process.name.replace(" ", "_")).pack(anchor="w", fill="x")
        self.reveal(screen)
        screen.lift()
        self.step_screen = screen

    # --- Salvar -------------------------------------------------------

    def base_name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    def save_current(self) -> bool:
        """Salva a entrada atual (resultado do último passo)."""
        return self.original is not None and self.save_as(self.working, "resultado")

    def save_preview(self):
        if self.preview_result is not None and self.preview_result.image is not None:
            self.save_as(self.preview_result.image, self.process.name.replace(" ", "_"))

    def save_as(self, image: np.ndarray, name: str) -> bool:
        """Pergunta onde salvar. Devolve True se a imagem foi salva."""
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"),
                                                       ("WebP", "*.webp")],
                                            initialfile=f"{self.base_name()}_{name}.png")
        if not path:
            return False
        try:
            save_image(path, image)
        except (ValueError, cv2.error) as e:   # cv2.error: extensão desconhecida
            messagebox.showerror("Erro", f"Não foi possível salvar a imagem.\n{e}")
            return False
        preview = self.preview_result.image if self.preview_result else None
        if image is self.working or image is preview:   # acessórias não contam como salvar
            self.saved.append(image)
        self.refresh_window()
        self.notify(f"Imagem salva em: {path}")
        return True

    def save_all(self, images: dict[str, np.ndarray], prefix: str):
        folder = filedialog.askdirectory(title="Pasta de destino")
        if not folder:
            return
        try:
            for name, image in images.items():
                save_image(os.path.join(folder, f"{self.base_name()}_{prefix}_{name}.png"), image)
            self.notify(f"{len(images)} imagens salvas em: {folder}")
        except ValueError as e:
            messagebox.showerror("Erro", str(e))
