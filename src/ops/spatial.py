import cv2
import numpy as np

def _odd(k: int):
    """Função para forçar tamanho ímpar para funções que o OpenCV exige esse requisito."""
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1

def gaussian_filter(image: np.ndarray, ksize: int = 5, sigma: float = 0.0):
    """
    Filtro de média gaussiana: média ponderada da vizinhança ksize x ksize,
    com pesos dados por uma gaussiana de desvio `sigma`. Se sigma = 0, o OpenCV calcula automaticamente com base no ksize.

    O kernel precisa ser ímpar. Com sigma = 0, o OpenCV calcula o sigma
    a partir do tamanho do kernel. Funciona em imagens em cinza e coloridas.
    """
    k = _odd(ksize)
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma)