import cv2
import numpy as np

def gaussian_filter(image: np.ndarray, ksize: int = 5, sigma: float = 0.0):
    """
    Filtro de média gaussiana: média ponderada da vizinhança ksize x ksize,
    com pesos dados por uma gaussiana de desvio `sigma`. Se sigma = 0, o OpenCV calcula automaticamente com base no ksize.

    O kernel precisa ser ímpar. Com sigma = 0, o OpenCV calcula o sigma
    a partir do tamanho do kernel. Funciona em imagens em cinza e coloridas.
    """

    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma)

def median_filter(image: np.ndarray, ksize: int=3):
    """Cada pixel vira a mediana da vizinhança ksize x ksize."""
    
    return cv2.medianBlur(image, ksize)

def min_filter(image: np.ndarray, ksize: int=3):
    """Escurece a imagem e reduz regiões claras. O filtro busca o menor valor de intensidade dentro da vizinhança do kernel e atribui esse valor ao centro"""
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.erode(image, kernel)

def max_filter(image: np.ndarray, ksize=3):
    """Clareia a imagem e expande regiões claras ou pontos brilhantes. O filtro substitui cada pixel pelo maior valor dentro de uma vizinhança/máscara"""
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.dilate(image, kernel)

def unsharp_mask(image: np.ndarray, weight: float = 0.5, ksize: int = 5, sigma: float = 0):
    blur = gaussian_filter(image, ksize, sigma)
    return cv2.addWeighted(image, 1 + weight, blur, -weight, 0)