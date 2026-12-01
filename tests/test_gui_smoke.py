import gc
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox

import numpy as np
import pytest

from core.io import save_image
from core.processes import PROCESSES
from gui.app import App


def pump(app: App, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.update()
        if app.pending_key is None and app.preview_job is None:
            return
        time.sleep(0.02)
    raise TimeoutError("A prévia não terminou dentro do tempo limite.")


def wrapped_lines(text: str, width: int, measure) -> int:
    lines = 1
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and measure(candidate) > width:
            lines += 1
            line = word
        else:
            line = candidate
    return lines


def test_gui_process_smoke(tmp_path, monkeypatch):
    gc_enabled = gc.isenabled()
    gc.disable()
    errors = []
    monkeypatch.setattr(
        messagebox, "showerror", lambda *args, **kwargs: errors.append(args))
    for name in ("showinfo",):
        monkeypatch.setattr(messagebox, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(messagebox, "askyesno", lambda *args, **kwargs: True)
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *args, **kwargs: True)
    for name in ("askopenfilename", "asksaveasfilename", "askdirectory"):
        monkeypatch.setattr(filedialog, name, lambda *args, **kwargs: "")

    try:
        app = App()
    except tk.TclError as error:
        if gc_enabled:
            gc.enable()
        gc.collect()
        pytest.skip(f"Tkinter sem display disponível: {error}")

    try:
        folder = tmp_path / "João"
        folder.mkdir()
        rng = np.random.default_rng(2026)
        gray = rng.integers(0, 256, (48, 64), dtype=np.uint8)
        color = np.stack((gray, np.roll(gray, 1, axis=1), 255 - gray), axis=2)
        paths = []
        for name, image in (("cinza.png", gray), ("cor.png", color)):
            path = folder / name
            save_image(str(path), image)
            paths.append(path)

        for path, is_gray in zip(paths, (True, False)):
            assert app.open_path(str(path))
            if not is_gray:
                app.convert_var.set(True)
                app.refresh_menu()
                assert app.input_panel.winfo_ismapped()
                assert app.preview_title.cget("text") == "Entrada atual (em cinza)"
                assert int(app.out_panel.grid_info()["column"]) == 2
                app.convert_var.set(False)
                app.refresh_menu()
            else:
                assert not app.input_panel.winfo_ismapped()
                assert int(app.out_panel.grid_info()["column"]) == 1

            for process in PROCESSES:
                if not process.available_for(is_gray):
                    continue
                app.choose_process(process)
                pump(app)
                app.update_idletasks()
                description_font = tkfont.nametofont(app.description_label.cget("font"))
                description_width = int(app.description_label.cget("wraplength"))
                assert wrapped_lines(
                    process.description, description_width, description_font.measure
                ) <= int(app.description_label.cget("height"))
                row_bottom = max(
                    (row.winfo_y() + row.winfo_height()
                     for row in app.params_frame.winfo_children()),
                    default=0,
                )
                assert row_bottom <= app.params_frame.winfo_height()
                assert app.status.cget("text") == ""
                if app.preview_result is not None and app.preview_result.image is not None:
                    before = len(app.history)
                    app.apply()
                    pump(app)
                    assert len(app.history) == before + 1
                    if before == 0:
                        app.convert_var.set(True)
                        app.refresh_menu()
                        assert app.preview_title.cget("text").endswith("(em cinza)")
                        app.convert_var.set(False)
                        app.refresh_menu()
                    app.undo()
                    pump(app)

            incompatible = next(p for p in PROCESSES if not p.available_for(is_gray))
            app.choose_process(incompatible)
            index = app.listed_processes.index(incompatible)
            app.listbox.selection_clear(0, "end")
            app.listbox.selection_set(index)
            notifications = []
            original_notify = app.notify
            app.notify = notifications.append
            app.on_select(None)
            app.notify = original_notify
            assert notifications
            assert "disponível apenas" in notifications[-1]

        threshold = next(p for p in PROCESSES if p.name == "Limiarização")
        app.choose_process(threshold)
        pump(app)
        param, value_var = app.param_vars["k"]
        field = tk.StringVar(master=app, value="127")
        app.commit_numeric(param, value_var, field)
        assert app.get_values()["k"] == 127
        app.report_callback_exception(RuntimeError, RuntimeError("falha de teste"), None)
        assert app.message.cget("text") == "Erro inesperado: falha de teste"
        assert errors[-1] == ("Erro inesperado", "falha de teste")
        field.set("abc")
        app.commit_numeric(param, value_var, field)
        assert app.get_values()["k"] == 127
    finally:
        app.destroy()
        if gc_enabled:
            gc.enable()
        gc.collect()
