"""
Interface de testes em Tkinter.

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
from dataclasses import dataclass, replace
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
ZOOM_STEP = 1.25       # fator de cada passo de zoom
ZOOM_MAX = 32.0        # ampliação máxima (3200%)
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

        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        for text, command in (("−", lambda: self.zoom(1 / ZOOM_STEP)),
                              ("+", lambda: self.zoom(ZOOM_STEP)),
                              ("Ajustar à janela", self.fit), ("100%", self.actual_size)):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=(0, 4))
        self.zoom_label = ttk.Label(bar)
        self.zoom_label.pack(side="left", padx=8)
        self.pixel_label = ttk.Label(bar)
        self.pixel_label.pack(side="right")

        self.canvas = tk.Canvas(self, bg="#404040", highlightthickness=0, cursor="fleur")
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
        tk.Label(self.window, text=self.text, bg="#ffffe0", fg="black",
                 relief="solid", borderwidth=1, padx=6, pady=2).pack()

    def hide(self, _event=None):
        if self.job is not None:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.window is not None:
            self.window.destroy()
            self.window = None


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

        self.params_process = None                 # processo com controles na caixa de parâmetros
        self.viewers = {}                          # "input"/"output" -> janela de zoom ao vivo
        self.process_var = tk.StringVar()          # processo marcado no menu Processos

        self.build_menu_bar()
        self.bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)

        # Barra de status, sempre visível no rodapé
        footer = ttk.Frame(self, padding=(12, 3))
        footer.pack(side="bottom", fill="x")
        ttk.Separator(self).pack(side="bottom", fill="x")
        self.message = ttk.Label(footer)
        self.message.pack(side="left")
        self.image_info = ttk.Label(footer)
        self.image_info.pack(side="right")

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
        for p, submenu in self.process_entries:
            submenu.entryconfigure(p.name, state=state(on_menu and p.available_for(self.is_gray)))

    def bind_shortcuts(self):
        def bind(sequence, command):
            self.bind(sequence, lambda _event: command())

        # Com Caps Lock a letra chega maiúscula: registra as duas formas
        for key, command in {"o": self.open_file, "s": self.save_current, "w": self.close_image,
                             "q": self.quit_app, "z": self.undo, "y": self.redo}.items():
            bind(f"<Control-{key}>", command)
            bind(f"<Control-{key.upper()}>", command)
        for key in "zZ":
            bind(f"<Control-Shift-{key}>", self.redo)
        bind("<Control-Return>", self.apply)
        bind("<F2>", self.zoom_input)
        bind("<F3>", self.zoom_output)
        bind("<F1>", self.show_shortcuts)
        bind("<Escape>", self.leave_step)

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
            self.show_menu()

    # --- Título, barra de status e alterações não salvas -------------

    @property
    def unsaved(self) -> bool:
        return bool(self.history) and not any(self.working is s for s in self.saved)

    @property
    def can_apply(self) -> bool:
        return self.preview_result is not None and self.preview_result.image is not None

    def notify(self, text: str):
        self.message.configure(text=text)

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
            self.clear()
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

    def clear(self):
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
            self.preview_job = None
        for widget in self.container.winfo_children():
            widget.destroy()

    def top_bar(self, back_command, title, back_text="← Voltar"):
        bar = ttk.Frame(self.container)
        bar.pack(fill="x", pady=(0, 10))
        ttk.Button(bar, text=back_text, command=back_command).pack(side="left")
        ttk.Label(bar, text=title, style="Title.TLabel").pack(side="left", padx=12)
        return bar

    def image_panel(self, parent, title, image, size):
        frame = ttk.Frame(parent, padding=6)
        ttk.Label(frame, text=title, style="Title.TLabel").pack()
        photo = to_photo(image, size)
        label = ttk.Label(frame, image=photo)
        self.make_clickable(label, lambda: ImageViewer(self, title, image))
        label.image = photo            # mantém a referência (senão o Tk apaga a imagem)
        label.pack()
        return frame

    # --- Tela 1: início ---------------------------------------------

    def show_start(self):
        self.clear()
        self.screen = "start"
        self.refresh_window()
        self.notify("Abra uma imagem para começar (Ctrl+O).")
        box = ttk.Frame(self.container)
        box.place(relx=0.5, rely=0.45, anchor="center")
        ttk.Label(box, text="Selecione uma imagem para começar",
                  style="Title.TLabel").pack(pady=10)
        ttk.Button(box, text="Abrir imagem...", command=self.open_file).pack()

    def open_file(self):
        if not self.confirm_discard():
            return
        path = filedialog.askopenfilename(title="Abrir imagem", filetypes=[
            ("Imagens", "*.png *.jpg *.jpeg *.webp"),
            ("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("WebP", "*.webp"),
        ])
        if not path:
            return
        try:
            image = load_image(path)
        except ValueError as e:
            messagebox.showerror("Erro", str(e))
            return

        self.close_viewers()
        self.path = path
        self.original = self.working = image
        self.history, self.redo_stack, self.saved = [], [], []
        self.convert_var.set(False)
        self.process = None
        self.show_menu()
        self.notify(f"Imagem aberta: {path}")

    # --- Tela 2: processos ------------------------------------------

    def show_menu(self):
        self.clear()
        self.screen = "menu"
        self.top_bar(self.close_image, os.path.basename(self.path), "Fechar imagem")

        body = ttk.Frame(self.container)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        history_box = ttk.LabelFrame(body, text="Histórico", padding=8)
        history_box.pack(side="right", fill="y")
        right = ttk.Frame(body, padding=(20, 0))
        right.pack(side="left", fill="both", expand=True)

        # Informações da imagem de entrada e conversão
        self.size_label = ttk.Label(left)
        self.size_label.pack(anchor="w")
        self.gray_label = ttk.Label(left)
        self.gray_label.pack(anchor="w")
        self.gray_check = ttk.Checkbutton(left, text="Converter para escala de cinza",
                                          variable=self.convert_var, command=self.refresh_menu)
        self.gray_check.pack(anchor="w", pady=6)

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
        filters = ttk.Frame(left)
        filters.pack(fill="x", pady=(0, 6))
        ttk.Label(filters, text="Categoria:").pack(side="left", padx=(0, 6))
        self.category_box = ttk.Combobox(filters, textvariable=self.category_var, state="readonly")
        self.category_box.pack(side="left", fill="x", expand=True)
        self.category_box.bind("<<ComboboxSelected>>", self.on_category)
        # A roda do mouse trocaria a categoria sem querer
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.category_box.bind(event, lambda _event: "break")

        list_box = ttk.Frame(left)
        list_box.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(list_box, width=34, exportselection=False, activestyle="none")
        list_scroll = ttk.Scrollbar(list_box, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=list_scroll.set)
        list_scroll.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="both", expand=True)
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
        Tooltip(self.apply_button, "Aplicar o processo à imagem (Ctrl+Enter)")
        self.restore_button = ttk.Button(actions, text="Restaurar parâmetros",
                                         command=self.restore_params)
        self.restore_button.pack(side="left", padx=6)
        Tooltip(self.restore_button, "Voltar aos valores padrão deste processo")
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
        self.make_clickable(self.preview, self.zoom_input)
        ttk.Button(self.input_panel, text="Ampliar (F2)", command=self.zoom_input).pack(pady=(4, 0))

        self.out_panel = ttk.Frame(main, padding=6)              # prévia do resultado
        self.out_panel.grid(row=0, column=1, sticky="n", padx=10)
        ttk.Label(self.out_panel, text="Prévia", style="Title.TLabel").pack()
        self.out_label = ttk.Label(self.out_panel)
        self.out_label.pack()
        self.make_clickable(self.out_label, self.zoom_output)
        out_buttons = ttk.Frame(self.out_panel)
        out_buttons.pack(pady=(4, 0))
        ttk.Button(out_buttons, text="Ampliar (F3)", command=self.zoom_output).pack(side="left")
        ttk.Button(out_buttons, text="Salvar prévia...",
                   command=self.save_preview).pack(side="left", padx=(6, 0))

        # Imagens acessórias, histogramas e métricas ficam embaixo
        self.extras = ttk.Frame(view.inner)
        self.extras.pack(anchor="nw", fill="x")

        # Histórico
        steps = ttk.Frame(history_box)
        steps.pack(fill="both", expand=True)
        self.history_list = tk.Listbox(steps, width=34, exportselection=False,
                                       activestyle="none")
        scroll_y = ttk.Scrollbar(steps, orient="vertical", command=self.history_list.yview)
        scroll_x = ttk.Scrollbar(steps, orient="horizontal", command=self.history_list.xview)
        self.history_list.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        scroll_y.pack(side="right", fill="y")
        scroll_x.pack(side="bottom", fill="x")
        self.history_list.pack(side="left", fill="both", expand=True)
        self.history_list.bind("<Double-Button-1>", self.view_step)
        ttk.Label(history_box, text="Duplo clique para rever um passo").pack(anchor="w", pady=(4, 0))
        buttons = ttk.Frame(history_box)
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
        self.update_viewer("input", self.image)

        everything = available_processes(self.is_gray)

        # Só lista categorias com processos para esta imagem (ex.: cinza não tem Decomposição)
        categories = [c for c in CATEGORIES if any(p.category == c for p in everything)]
        self.category_box.configure(values=(ALL, *categories))
        if self.category_var.get() not in categories:
            self.category_var.set(ALL)

        chosen = self.category_var.get()
        self.available = (everything if chosen == ALL
                          else [p for p in everything if p.category == chosen])
        names = tuple(p.name for p in self.available)
        if self.listbox.get(0, "end") != names:   # lista igual: mantém a rolagem
            self.listbox.delete(0, "end")
            self.listbox.insert("end", *names)
        self.listbox.selection_clear(0, "end")

        if self.process in self.available:
            i = self.available.index(self.process)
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
            self.process = self.available[selection[0]]
            self.build_params()

    def build_params(self):
        if self.process is not None and self.process is self.params_process:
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
            self.update_viewer("output", result.image)
            self.out_panel.grid()
        else:
            self.out_panel.grid_remove()
            viewer = self.viewers.pop("output", None)   # não há prévia: fecha a ampliação
            if viewer is not None and viewer.winfo_exists():
                viewer.destroy()
        # Decomposições não têm saída principal: usam o Aplicar de cada acessória
        self.apply_button.state(["!disabled"] if has_image else ["disabled"])

        if result is not None:
            self.render_outputs(self.extras, result, self.process.name.replace(" ", "_"))

    def apply(self):
        """Confirma a prévia atual: ela entra na pilha e vira a entrada do próximo processo."""
        if self.screen != "menu" or self.process is None:
            return
        self.update_preview()   # garante prévia em dia (reaproveita o cache se não mudou)
        result = self.preview_result
        if result is None or result.image is None:
            return
        self.commit_result(result)

    def apply_accessory(self, name: str):
        """Aplica uma imagem acessória (ex.: um canal da decomposição) como novo passo."""
        self.update_preview()
        result = self.preview_result
        if result is None or name not in result.images:
            return
        # O passo guarda a acessória escolhida como saída principal
        self.commit_result(replace(result, image=result.images[name]), output=name)

    def commit_result(self, result: ProcessResult, output: str = ""):
        step = Step(self.process, self.get_values(), result, self.image,
                    prev_working=self.working, prev_convert=self.convert_var.get(),
                    output=output)
        self.commit(step)

    # --- Histórico ---------------------------------------------------

    def refresh_history(self):
        self.history_list.delete(0, "end")
        for i, step in enumerate(self.history, 1):
            text = f"{i}. {step.name}"
            if step.values:
                text += f"  ({describe_values(step.process, step.values)})"
            self.history_list.insert("end", text)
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
        self.clear()
        self.screen = "step"
        result = step.result
        title = f"{step.name} (passo {self.history.index(step) + 1})"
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
            # Sem saída principal (decomposições), as acessórias podem ser aplicadas
            can_apply = self.screen == "menu" and result.image is None
            for name, img in result.images.items():
                panel = self.image_panel(row, name, img, ACCESSORY_SIZE)
                panel.pack(side="left", padx=10)
                buttons = ttk.Frame(panel)
                buttons.pack(pady=(4, 0))
                if can_apply:
                    button = ttk.Button(buttons, text="Aplicar",
                                        command=lambda n=name: self.apply_accessory(n))
                    button.pack(side="left", padx=(0, 6))
                    Tooltip(button, f"Usar {name} como entrada do próximo processo")
                ttk.Button(buttons, text="Salvar...",
                           command=lambda n=name, i=img: self.save_as(i, f"{prefix}_{n}")
                           ).pack(side="left")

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
