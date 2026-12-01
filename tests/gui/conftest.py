import gc
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import pytest

from core.io import save_image
from gui.app import App


@pytest.fixture
def image_kind(request):
    return getattr(request, "param", "gray")


@pytest.fixture
def sample_images(tmp_path):
    folder = tmp_path / "João"
    folder.mkdir()
    y, x = np.indices((48, 64))
    gray = ((x * 7 + y * 13) % 256).astype(np.uint8)
    color = np.stack(((x * 3) % 256, (y * 5) % 256, ((x + y) * 7) % 256), axis=2)
    color = color.astype(np.uint8)
    paths = {}
    for name, image in (("cinza.png", gray), ("cor.png", color)):
        path = folder / name
        save_image(str(path), image)
        paths[name.removesuffix(".png")] = path
    return {"folder": folder, "gray": (paths["cinza"], gray), "color": (paths["cor"], color)}


@pytest.fixture
def app(image_kind, sample_images, monkeypatch):
    messages = []
    save_target = {"path": ""}
    for name in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(
            messagebox, name, lambda *args, _name=name, **kwargs: messages.append((_name, args)))
    monkeypatch.setattr(messagebox, "askyesno", lambda *args, **kwargs: True)
    monkeypatch.setattr(messagebox, "askyesnocancel", lambda *args, **kwargs: True)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda *args, **kwargs: "")
    monkeypatch.setattr(filedialog, "askdirectory", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        filedialog, "asksaveasfilename", lambda *args, **kwargs: save_target["path"])

    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        window = App()
    except tk.TclError as error:
        if gc_enabled:
            gc.enable()
        gc.collect()
        pytest.skip(f"Tkinter sem display disponível: {error}")

    window.test_messages = messages
    window.test_save_target = save_target
    window.test_folder = sample_images["folder"]
    window.test_image_kind = image_kind
    window.test_image_path, _ = sample_images[image_kind]
    try:
        assert window.open_path(str(window.test_image_path))
        window.test_image = window.image.copy()
        yield window
    finally:
        window.destroy()
        if gc_enabled:
            gc.enable()
        gc.collect()
