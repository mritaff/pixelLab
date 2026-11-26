import cv2
import numpy as np

def is_grayscale(image: np.ndarray, tol: int = 0) -> bool:
    """
    True se a imagem tem 1 canal ou se B, G e R são iguais.

    `tol` é a diferença máxima aceita entre canais. Use 0 para formatos
    sem perda (PNG) e um valor pequeno para JPEG/WebP, cuja compressão
    pode criar diferenças mínimas em imagens que na verdade são cinza.
    """
    if image.ndim == 2 or image.shape[2] == 1:
        return True
    b, g, r = (image[:, :, i].astype(np.int16) for i in range(3))
    return np.abs(b - g).max() <= tol and np.abs(g - r).max() <= tol

def to_gray(image: np.ndarray) -> np.ndarray:
    """Devolve a imagem com 1 canal (não altera se já estiver em cinza)."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)

def split_rgb(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separa os canais R, G e B (o OpenCV guarda em ordem BGR)."""
    b, g, r = cv2.split(image)
    return r, g, b

def split_hsv(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separa os canais H, S e V.

    No OpenCV, H vai de 0 a 179 (graus / 2). Ele é reescalado para 0–255
    para ser exibido como imagem em cinza com contraste completo.
    """
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    h = np.rint(h.astype(np.float32) * 255 / 179).astype(np.uint8)
    return h, s, v
