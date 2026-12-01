"""Aparência da interface: cores, fontes e estilos do Tkinter."""
import base64
import tkinter as tk
from tkinter import font, ttk

import cv2
import numpy as np

WORKSPACE = "#282828"   # área das imagens
GAP = "#383838"         # bordas e vãos entre painéis
HEADER = "#424242"      # faixa de título dos painéis e barra de abas
FIELD = "#454545"       # listas e campos
PANEL = "#535353"       # fundo dos painéis
RAISED = "#636363"      # botões
HOVER = "#707070"
TEXT = "#e6e6e6"
MUTED = "#bdbdbd"
DISABLED = "#8c8c8c"
ACCENT = "#2f6db5"      # seleção e ação principal
ERROR = "#ffb3a7"

FONTS = ("Segoe UI", "Helvetica Neue", "Liberation Sans", "Noto Sans")


def _bgr(color: str) -> tuple[int, ...]:
    """Converte "#rrggbb" para a ordem do OpenCV."""
    return tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))


def _photo(image: np.ndarray) -> tk.PhotoImage:
    return tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", image)[1]).decode())


def _checkbox(border: str, fill: str, tick: str | None) -> tk.PhotoImage:
    """Desenha a caixinha do checkbox (em tamanho maior e reduzida, para suavizar)."""
    big = np.full((112, 112, 3), _bgr(fill), np.uint8)
    cv2.rectangle(big, (0, 0), (111, 111), _bgr(border), 16)
    if tick:
        points = np.array([[26, 58], [48, 80], [88, 34]])
        cv2.polylines(big, [points], False, _bgr(tick), 14, cv2.LINE_AA)
    small = cv2.resize(big, (14, 14), interpolation=cv2.INTER_AREA)
    small = cv2.copyMakeBorder(small, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=_bgr(PANEL))
    return _photo(small)


# Estilos de Frame e Label: nome -> (fundo, texto, fonte)
STYLES = {
    "Panel": (PANEL, TEXT, "TkDefaultFont"),
    "Muted": (PANEL, MUTED, "TkDefaultFont"),
    "Workspace": (WORKSPACE, MUTED, "TkDefaultFont"),
    "WorkspaceMutedSmall": (WORKSPACE, MUTED, "TkSmallCaptionFont"),
    "WorkspaceTitle": (WORKSPACE, TEXT, "BoldFont"),
    "WorkspaceError": (WORKSPACE, ERROR, "TkDefaultFont"),
    "Header": (HEADER, MUTED, "TkDefaultFont"),
    "Gap": (GAP, MUTED, "TkDefaultFont"),
}


# Frame e Label são do tk, e não do ttk: a janela deles já nasce com a cor de fundo certa.
# Os do ttk aparecem como retângulos escuros até serem desenhados (a tela pisca).

class Frame(tk.Frame):
    def __init__(self, parent, style: str = "Panel", padding: int | tuple[int, int] = 0, **options):
        padx, pady = padding if isinstance(padding, tuple) else (padding, padding)
        super().__init__(parent, bg=STYLES[style][0], padx=padx, pady=pady, **options)


class Label(tk.Label):
    def __init__(self, parent, style: str = "Panel", **options):
        bg, fg, name = STYLES[style]
        options = {"padx": 0, "pady": 0, **options}
        super().__init__(parent, bg=bg, fg=fg, font=name, borderwidth=0, anchor="w", **options)


def apply_theme(root: tk.Tk):
    """Aplica o tema. Chame antes de criar os widgets."""
    installed = font.families(root)
    family = next((f for f in FONTS if f in installed), None)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont",
                 "TkCaptionFont", "TkSmallCaptionFont", "TkTooltipFont"):
        f = font.nametofont(name)
        f.configure(size=9 if "Small" in name or "Tooltip" in name else 10)
        if family:
            f.configure(family=family)
    root.bold_font = font.Font(root, font="TkDefaultFont", name="BoldFont")   # guarda a referência
    root.bold_font.configure(weight="bold")

    root.configure(bg=WORKSPACE)
    for option, value in {
        "*Menu.background": PANEL, "*Menu.foreground": TEXT,
        "*Menu.activeBackground": ACCENT, "*Menu.activeForeground": "#ffffff",
        "*Menu.disabledForeground": DISABLED, "*Menu.selectColor": TEXT,
        "*Menu.relief": "flat", "*Menu.borderWidth": 1, "*Menu.activeBorderWidth": 0,
        "*Listbox.background": FIELD, "*Listbox.foreground": TEXT,
        "*Listbox.selectBackground": ACCENT, "*Listbox.selectForeground": "#ffffff",
        "*Listbox.relief": "flat", "*Listbox.borderWidth": 6, "*Listbox.highlightThickness": 0,
    }.items():
        root.option_add(option, value)

    style = ttk.Style(root)
    style.theme_use("clam")                # o único tema nativo que aceita todas as cores
    style.configure(".", background=PANEL, foreground=TEXT, bordercolor=GAP, darkcolor=PANEL,
                    lightcolor=PANEL, troughcolor=FIELD, fieldbackground=FIELD, focuscolor=MUTED,
                    selectbackground=ACCENT, selectforeground="#ffffff", insertcolor=TEXT)
    style.map(".", foreground=[("disabled", DISABLED)], background=[("disabled", PANEL)])

    def button(name, normal, hover, text=TEXT):
        style.configure(name, background=normal, foreground=text, bordercolor=GAP, relief="flat",
                        lightcolor=normal, darkcolor=normal, padding=(10, 3), width=0)
        disabled = PANEL if normal in (RAISED, ACCENT) else normal
        style.map(name, background=[("disabled", disabled), ("active", hover)],
                  lightcolor=[("disabled", disabled), ("active", hover)],
                  darkcolor=[("disabled", disabled), ("active", hover)],
                  foreground=[("disabled", DISABLED)])

    button("TButton", RAISED, HOVER)
    button("Accent.TButton", ACCENT, "#3b7dca", "#ffffff")
    button("Workspace.TButton", GAP, RAISED)
    button("Tab.TButton", PANEL, HOVER)
    style.configure("Tab.TButton", bordercolor=PANEL, padding=(6, 3))

    style.configure("TCombobox", arrowcolor=TEXT, background=FIELD, padding=(6, 3),
                    lightcolor=FIELD, darkcolor=FIELD)
    style.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)],
              background=[("active", HOVER), ("readonly", FIELD)],
              selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", TEXT)],
              bordercolor=[("focus", MUTED)])
    style.configure("Numeric.TEntry", fieldbackground=FIELD, foreground=TEXT,
                    insertcolor=TEXT, focuscolor=MUTED, padding=(5, 2))
    style.map("Numeric.TEntry", bordercolor=[("focus", MUTED)])

    # Barras de rolagem finas e sem setas
    for side, sticky in (("Vertical", "ns"), ("Horizontal", "ew")):
        style.layout(f"{side}.TScrollbar", [(f"{side}.Scrollbar.trough", {
            "sticky": sticky, "children": [(f"{side}.Scrollbar.thumb", {"expand": True, "sticky": "nswe"})]})])
    style.configure("TScrollbar", background=HOVER, troughcolor=GAP, bordercolor=GAP,
                    lightcolor=HOVER, darkcolor=HOVER, gripcount=0, arrowsize=10)
    style.map("TScrollbar", background=[("disabled", GAP), ("active", DISABLED)],
              lightcolor=[("disabled", GAP)], darkcolor=[("disabled", GAP)])

    # Slider: trilho de uma linha e marcador pequeno, desenhados como imagens
    track = np.full((16, 8, 3), _bgr(PANEL), np.uint8)
    track[7:9] = _bgr(GAP)
    thumb = np.full((16, 8, 3), _bgr(MUTED), np.uint8)
    root.slider_images = (_photo(track), _photo(thumb),
                          _photo(np.full((16, 8, 3), 255, np.uint8)))
    track, thumb, active = root.slider_images
    style.element_create("Flat.trough", "image", track, border=(2, 0), sticky="ew")
    style.element_create("Flat.slider", "image", thumb, ("active", active), ("focus", active))
    style.layout("Horizontal.TScale", [("Flat.trough", {"sticky": "ew", "children": [
        ("Flat.slider", {"side": "left", "sticky": ""})]})])

    root.checkbox_images = (_checkbox(MUTED, FIELD, None), _checkbox(MUTED, FIELD, "#ffffff"),
                            _checkbox(DISABLED, PANEL, None))
    off, on, disabled = root.checkbox_images
    style.element_create("Flat.indicator", "image", off, ("disabled", disabled), ("selected", on))
    style.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
        ("Flat.indicator", {"side": "left"}), ("Checkbutton.label", {"side": "left"})]})])
    style.configure("TCheckbutton", focuscolor=MUTED)
    style.map("TCheckbutton", background=[("active", PANEL)],
              focuscolor=[("focus", MUTED)])
