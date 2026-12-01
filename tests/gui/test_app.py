import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import pytest
from PIL import ImageGrab

from core.io import load_image, save_image
from core.processes import PROCESSES
from gui.app import App, ScrollFrame, Slider, describe_values
from gui.logic import unavailable_reason


REPOSITORY = Path(__file__).resolve().parents[2]
SCENARIOS = tuple(
    (kind, process)
    for kind in ("gray", "color")
    for process in PROCESSES
    if process.available_for(kind == "gray")
)


def pump(app: App, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.update()
        if app.pending_key is None and app.preview_job is None:
            return
        time.sleep(0.02)
    raise AssertionError("A prévia não terminou em 15 segundos.")


def set_resolution(app: App, resolution: str) -> tuple[int, int]:
    width, height = (int(value) for value in resolution.split("x"))
    screen_width, screen_height = app.winfo_screenwidth(), app.winfo_screenheight()
    if screen_width < width or screen_height < height:
        pytest.skip(
            f"Display de {screen_width}x{screen_height} não comporta a resolução "
            f"solicitada de {width}x{height}.")
    try:
        app.state("normal")
        app.attributes("-zoomed", False)
    except tk.TclError:
        pass
    app.geometry(f"{width}x{height}+0+0")
    app.update()
    actual_size = app.winfo_width(), app.winfo_height()
    if actual_size != (width, height):
        pytest.skip(
            f"Gerenciador de janelas limitou a janela a {actual_size[0]}x{actual_size[1]}; "
            f"não foi possível definir {width}x{height}.")
    return width, height


def widgets_below(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets_below(child)


def assert_no_clipping(app: App) -> None:
    app.update_idletasks()
    text_widgets = (
        tk.Label, tk.Entry, tk.Listbox, ttk.Label, ttk.Button, ttk.Entry,
        ttk.Checkbutton, ttk.Combobox,
    )
    for widget in widgets_below(app):
        if not widget.winfo_ismapped():
            continue
        actual_width, actual_height = widget.winfo_width(), widget.winfo_height()
        required_width, required_height = widget.winfo_reqwidth(), widget.winfo_reqheight()
        if isinstance(widget, text_widgets):
            assert actual_width >= required_width, (
                f"{widget}: largura {actual_width} < requisitada {required_width}")
            assert actual_height >= required_height, (
                f"{widget}: altura {actual_height} < requisitada {required_height}")

        parent = widget.master
        x, y = widget.winfo_x(), widget.winfo_y()
        parent_width, parent_height = parent.winfo_width(), parent.winfo_height()
        is_scroll_content = (
            isinstance(parent, tk.Canvas)
            and isinstance(parent.master, ScrollFrame)
            and parent.master.inner is widget
        )
        assert x >= 0 and y >= 0, f"{widget}: posição negativa ({x}, {y})"
        assert x + actual_width <= parent_width, (
            f"{widget}: ultrapassa a largura do pai ({x + actual_width} > {parent_width})")
        if not is_scroll_content:
            assert y + actual_height <= parent_height, (
                f"{widget}: ultrapassa a altura do pai ({y + actual_height} > {parent_height})")

    for widget in widgets_below(app):
        if isinstance(widget, ScrollFrame) and widget.winfo_ismapped():
            bounds = widget.canvas.bbox("all")
            if bounds is not None:
                assert bounds[0] >= 0 and bounds[2] <= widget.canvas.winfo_width(), (
                    f"Rolagem horizontal necessária: conteúdo {bounds}, "
                    f"canvas {widget.canvas.winfo_width()} px")


def assert_result_equal(actual, expected) -> None:
    assert (actual.image is None) == (expected.image is None)
    if expected.image is not None:
        np.testing.assert_array_equal(actual.image, expected.image)
    assert actual.images.keys() == expected.images.keys()
    for name in expected.images:
        np.testing.assert_array_equal(actual.images[name], expected.images[name])
    assert actual.histograms.keys() == expected.histograms.keys()
    for name in expected.histograms:
        np.testing.assert_array_equal(actual.histograms[name], expected.histograms[name])
    assert actual.info == expected.info


def numeric_entries(app: App):
    return [
        widget for widget in widgets_below(app.params_frame)
        if isinstance(widget, ttk.Entry) and widget.cget("style") == "Numeric.TEntry"
    ]


@pytest.mark.parametrize(("image_kind", "process"), SCENARIOS,
                         ids=lambda value: value.name if hasattr(value, "name") else value)
def test_process_preview_apply_history_and_save(app, image_kind, process, monkeypatch):
    if process.name.startswith("Ruído"):
        default_rng = np.random.default_rng
        monkeypatch.setattr(
            np.random, "default_rng",
            lambda seed=None: default_rng(2026 if seed is None else seed),
        )

    app.choose_process(process)
    entries = numeric_entries(app)
    numeric_parameters = [(param, var) for param, var in app.param_vars.values()
                         if param.kind in ("int", "float")]
    assert len(entries) == len(numeric_parameters)

    for entry, (param, variable) in zip(entries, numeric_parameters):
        value_text = f"{param.default:g}"
        entry.focus_force()
        entry.delete(0, "end")
        entry.insert(0, value_text)
        entry.event_generate("<KeyPress-Return>")
        app.update()
        value = app.get_values()[param.name]
        expected = int(round(param.default)) if param.kind == "int" else param.default
        assert value == pytest.approx(expected)

    pump(app)
    assert app.status.cget("text") == ""
    expected_result = process.apply(app.test_image, **app.get_values())
    assert_result_equal(app.preview_result, expected_result)

    if expected_result.image is None:
        assert "disabled" in app.apply_button.state()
        return

    before = len(app.history)
    app.apply()
    pump(app)
    assert len(app.history) == before + 1
    np.testing.assert_array_equal(app.working, expected_result.image)

    app.undo()
    pump(app)
    assert len(app.history) == before
    app.redo()
    pump(app)
    np.testing.assert_array_equal(app.working, expected_result.image)

    output_folder = app.test_folder / "saídas"
    output_folder.mkdir(exist_ok=True)
    target = output_folder / "resultado.png"
    app.test_save_target["path"] = str(target)
    assert app.save_as(app.working, "resultado")
    np.testing.assert_array_equal(load_image(str(target)), expected_result.image)


@pytest.mark.parametrize("process_name", ("Decomposição RGB", "Decomposição HSV"))
@pytest.mark.parametrize("image_kind", ("color",))
def test_decomposition_applies_and_saves_channel(app, process_name):
    process = next(p for p in PROCESSES if p.name == process_name)
    app.choose_process(process)
    pump(app)
    result = process.apply(app.test_image, **app.get_values())
    assert result.image is None
    assert "disabled" in app.apply_button.state()

    button = next(
        widget for widget in widgets_below(app.outputs)
        if isinstance(widget, ttk.Button) and widget.cget("text") == "Aplicar"
    )
    channel = next(iter(result.images))
    button.invoke()
    pump(app)
    assert len(app.history) == 1
    assert app.history[-1].output == channel
    np.testing.assert_array_equal(app.working, result.images[channel])

    app.undo()
    pump(app)
    app.redo()
    pump(app)
    np.testing.assert_array_equal(app.working, result.images[channel])

    target = app.test_folder / "saídas" / "canal.png"
    target.parent.mkdir(exist_ok=True)
    app.test_save_target["path"] = str(target)
    assert app.save_as(app.working, "canal")
    np.testing.assert_array_equal(load_image(str(target)), result.images[channel])


@pytest.mark.parametrize(
    ("image_kind", "process_name"),
    (("gray", "Decomposição RGB"), ("color", "Equalização de histograma")),
)
def test_incompatible_process_and_gray_conversion(app, image_kind, process_name):
    process = next(p for p in PROCESSES if p.name == process_name)
    index = app.listed_processes.index(process)
    app.listbox.selection_clear(0, "end")
    app.listbox.selection_set(index)
    app.on_select(None)
    reason = unavailable_reason(process, app.is_gray)
    assert reason is not None
    assert f"{process.name}: {reason}." in app.message.cget("text")

    if image_kind == "color":
        app.convert_var.set(True)
        app.refresh_menu()
        assert app.input_panel.winfo_ismapped()
        assert app.preview_title.cget("text") == "Entrada atual (em cinza)"
        assert int(app.out_panel.grid_info()["column"]) == 2
        app.choose_process(process)
        pump(app)
        assert app.status.cget("text") == ""


def test_interface_polish(app):
    assert tuple(map(int, app.minsize())) == (1100, 650)

    app.show_start()
    app.update_idletasks()
    start_text = " ".join(
        widget.cget("text") for widget in widgets_below(app)
        if isinstance(widget, (tk.Label, ttk.Label))
    )
    assert "Formatos aceitos: PNG, JPG, WebP" in start_text
    assert "Ctrl+O" in start_text
    assert app.bind("<Control-o>")

    app.open_path(str(app.test_image_path))
    process = next(p for p in PROCESSES if p.name == "Máscara de aguçamento")
    app.choose_process(process)
    pump(app)
    assert app.out_title.cget("text") == f"Prévia: {process.name}"
    assert app.out_params.cget("text") == describe_values(process, app.get_values())

    app.open_path(str(app.test_folder / "cor.png"))
    process = next(p for p in PROCESSES if p.name == "Decomposição RGB")
    app.choose_process(process)
    pump(app)
    assert "disabled" in app.apply_button.state()
    assert app.apply_tooltip.text == (
        "Este processo não gera imagem principal; use o Aplicar de cada imagem abaixo")

    style = ttk.Style(app)
    assert style.lookup("Numeric.TEntry", "focuscolor")
    assert style.lookup("TCheckbutton", "focuscolor")
    assert style.map("TCheckbutton", "focuscolor")

    overlay = app.runner.overlay
    overlay.show()
    assert overlay.cget("cursor") == "watch"
    overlay.hide()
    assert overlay.cget("cursor") == ""

    app.preview_failed(RuntimeError("erro interno\ntraceback"))
    message = app.status.cget("text")
    assert message.startswith("Não foi possível gerar a prévia.")
    assert "traceback" not in message.lower()


def test_numeric_entry_and_slider_keep_mill_precision(app):
    process = next(p for p in PROCESSES if p.name == "Ruído sal")
    app.choose_process(process)
    pump(app)
    entry = numeric_entries(app)[0]
    entry.focus_force()
    app.update()
    entry.delete(0, "end")
    entry.insert(0, "0.001")
    entry.event_generate("<KeyPress-Return>")
    app.update()
    assert app.get_values()["density"] == 0.001
    assert entry.get() == "0.001"

    slider = next(
        widget for widget in widgets_below(app.params_frame)
        if isinstance(widget, Slider)
    )
    slider.move_to(0.002)
    assert app.get_values()["density"] == 0.002
    assert entry.get() == "0.002"


LAYOUT_SCENARIOS = (
    ("gray", "Fatiamento por intensidade"),
    ("gray", "Máscara de aguçamento"),
    ("gray", "Passa-alta Butterworth"),
    ("gray", "Gradiente de Sobel"),
    ("gray", "Realce por Laplaciano"),
    ("gray", "Equalização de histograma"),
    ("gray", "Ruído gaussiano"),
    ("color", "Decomposição RGB"),
)


@pytest.mark.parametrize("resolution", ("1366x768", "1920x1080"))
@pytest.mark.parametrize(("image_kind", "process_name"), LAYOUT_SCENARIOS)
def test_layout_has_no_clipping(app, image_kind, process_name, resolution):
    set_resolution(app, resolution)
    process = next(p for p in PROCESSES if p.name == process_name)
    app.choose_process(process)
    pump(app)
    assert_no_clipping(app)


def capture(app: App, name: str, width: int, height: int) -> None:
    app.update()
    app.update_idletasks()
    display = os.environ.get("DISPLAY")
    image = ImageGrab.grab(
        bbox=(0, 0, width, height),
        xdisplay=display if display else None,
    )
    path = REPOSITORY / "artifacts" / "screenshots" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    assert image.size == (width, height)


def wait_for_histograms(app: App, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.update()
        future = app.histogram_future
        if future is not None and future.done() and app.histogram_poll_job is None:
            return
        time.sleep(0.02)
    raise AssertionError("Os histogramas não ficaram prontos em 15 segundos.")


@pytest.mark.parametrize("resolution", ("1366x768", "1920x1080"))
def test_screenshots_for_evaluation_scenarios(app, sample_images, resolution):
    width, height = set_resolution(app, resolution)
    size = f"{width}x{height}"
    gray = np.tile(sample_images["gray"][1], (8, 8))
    color = np.tile(sample_images["color"][1], (8, 8, 1))
    gray_path = app.test_folder / "captura_cinza.png"
    color_path = app.test_folder / "captura_cor.png"
    save_image(str(gray_path), gray)
    save_image(str(color_path), color)

    app.show_start()
    app.update()
    capture(app, f"inicial_{size}.png", width, height)

    assert app.open_path(str(gray_path))
    threshold = next(p for p in PROCESSES if p.name == "Limiarização")
    app.choose_process(threshold)
    pump(app)
    capture(app, f"processos_cinza_{size}.png", width, height)

    assert app.open_path(str(color_path))
    unsharp = next(p for p in PROCESSES if p.name == "Máscara de aguçamento")
    app.choose_process(unsharp)
    pump(app)
    capture(app, f"processos_cor_{size}.png", width, height)

    sobel = next(p for p in PROCESSES if p.name == "Gradiente de Sobel")
    app.choose_process(sobel)
    pump(app)
    capture(app, f"sobel_{size}.png", width, height)

    highpass = next(p for p in PROCESSES if p.name == "Passa-alta gaussiano")
    app.choose_process(highpass)
    pump(app)
    capture(app, f"passa_alta_{size}.png", width, height)

    assert app.open_path(str(gray_path))
    equalization = next(p for p in PROCESSES if p.name == "Equalização de histograma")
    app.choose_process(equalization)
    pump(app)
    app.histograms_var.set(True)
    app.refresh_histogram_display()
    wait_for_histograms(app)
    capture(app, f"equalizacao_histogramas_{size}.png", width, height)

    app.histograms_var.set(False)
    app.refresh_histogram_display()
    assert app.open_path(str(color_path))
    decomposition = next(p for p in PROCESSES if p.name == "Decomposição RGB")
    app.choose_process(decomposition)
    pump(app)
    capture(app, f"decomposicao_{size}.png", width, height)
