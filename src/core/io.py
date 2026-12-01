import os
import cv2
import numpy as np
import tkinter as tk

from tkinter import filedialog
from ops.color import is_grayscale, to_gray

SUPPORTED = (".png", ".jpg", ".jpeg", ".webp")
LOSSY = (".jpg", ".jpeg", ".webp")
LOSSY_TOLERANCE = 3   # diferença entre canais aceita como "cinza" em formatos com perda

def open_file():

    root = tk.Tk()
    root.withdraw()

    image_path = filedialog.askopenfilename(
        title="Selecione uma imagem",
        filetypes=[
            ("Arquivos de imagem", "*.jpg *.jpeg *.png *.bmp *.webp"),
        ]
    )

    return image_path

def show_image(image):

    cv2.imshow("Imagem Selecionada", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Converte intensidades para 8 bits, preservando a faixa representável."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return np.rint(image.astype(np.float32) / 257).astype(np.uint8)
    if np.issubdtype(image.dtype, np.bool_):
        return image.astype(np.uint8) * 255
    if np.issubdtype(image.dtype, np.unsignedinteger):
        maximum = np.iinfo(image.dtype).max
        return np.rint(image.astype(np.float64) * (255 / maximum)).astype(np.uint8)
    if np.issubdtype(image.dtype, np.signedinteger):
        limits = np.iinfo(image.dtype)
        scaled = (image.astype(np.float64) - limits.min) * (255 / (limits.max - limits.min))
        return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8)
    if np.issubdtype(image.dtype, np.floating):
        scale = 255 if image.size and np.nanmax(image) <= 1 else 1
        return np.rint(np.clip(image * scale, 0, 255)).astype(np.uint8)
    raise ValueError(f"Tipo de imagem não suportado: {image.dtype}")


def load_image(path: str) -> np.ndarray:
    """
    Lê PNG, JPEG ou WebP e padroniza o formato:
      - imagem em cinza -> array 2D (altura, largura)
      - imagem colorida -> array 3D BGR (altura, largura, 3)

    Assim, no resto do programa, `image.ndim == 2` basta para saber se é cinza.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Formato não suportado: {ext}")

    # JPEG não tem alpha. IMREAD_COLOR aplica a rotação EXIF (fotos de celular),
    # que o IMREAD_UNCHANGED ignoraria.
    flag = cv2.IMREAD_COLOR if ext in (".jpg", ".jpeg") else cv2.IMREAD_UNCHANGED
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, flag)
    except (OSError, cv2.error) as error:
        raise ValueError(f"Não foi possível ler a imagem: {path}") from error
    if image is None:
        raise ValueError(f"Não foi possível ler a imagem: {path}")

    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 2:       # cinza + alpha
            image = image[:, :, 0]
        elif channels == 4:     # descarta o canal alpha
            image = image[:, :, :3]
        elif channels != 3:
            raise ValueError(f"Formato de canais não suportado: {channels}")

    image = _to_uint8(image)

    tol = LOSSY_TOLERANCE if ext in LOSSY else 0
    if is_grayscale(image, tol):
        return to_gray(image)
    return image


def save_image(path: str, image: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Formato não suportado: {ext}")
    try:
        success, encoded = cv2.imencode(ext, image)
        if success:
            encoded.tofile(path)
            return
    except (OSError, cv2.error) as error:
        raise ValueError(f"Não foi possível salvar a imagem: {path}") from error
    if not success:
        raise ValueError(f"Não foi possível salvar a imagem: {path}")
