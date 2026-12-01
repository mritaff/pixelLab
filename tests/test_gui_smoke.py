import time
import tkinter as tk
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


def test_gui_process_smoke(tmp_path, monkeypatch):
    for name in ("showerror", "showinfo"):
        monkeypatch.setattr(messagebox, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(messagebox, "askyesno", lambda *args, **kwargs: True)
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *args, **kwargs: True)
    for name in ("askopenfilename", "asksaveasfilename", "askdirectory"):
        monkeypatch.setattr(filedialog, name, lambda *args, **kwargs: "")

    try:
        app = App()
    except tk.TclError as error:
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
            for process in PROCESSES:
                if not process.available_for(is_gray):
                    continue
                app.choose_process(process)
                pump(app)
                assert app.status.cget("text") == ""
                if app.preview_result is not None and app.preview_result.image is not None:
                    before = len(app.history)
                    app.apply()
                    pump(app)
                    assert len(app.history) == before + 1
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
        field.set("abc")
        app.commit_numeric(param, value_var, field)
        assert app.get_values()["k"] == 127
    finally:
        app.destroy()
