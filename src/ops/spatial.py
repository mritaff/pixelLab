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

def _to_display(values: np.ndarray) -> np.ndarray:
    """Reescala valores reais (podem ser negativos) para [0, 255] por min-máx, para exibição."""
    return cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def laplacian_kernel(ksize: int = 3) -> np.ndarray:
    """
    Kernel Laplaciano ksize x ksize: todos os coeficientes 1 e o centro 1 − ksize².
    Com ksize = 3 é o kernel de 8 vizinhos do Gonzalez:
        [[1,  1, 1],
         [1, -8, 1],
         [1,  1, 1]]
    A soma é zero, então regiões de intensidade constante têm resposta nula.
    """
    kernel = np.ones((ksize, ksize), dtype=np.float64)
    kernel[ksize // 2, ksize // 2] = 1 - ksize * ksize
    return kernel


def laplacian_enhance(image: np.ndarray, ksize: int = 3,
                      weight: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Realce por Laplaciano: g = f − c · ∇²f  (sinal negativo porque o centro do kernel é negativo).

    O Laplaciano é multiplicado por 8 / (ksize² − 1) para que todas as janelas tenham
    a mesma escala do kernel 3x3 (com ksize = 3 e c = 1, é exatamente a fórmula do livro).
    Em imagens coloridas, cada canal é realçado separadamente.

    Retorna (imagem realçada, Laplaciano ajustado para exibição em [0, 255]).
    """
    kernel = laplacian_kernel(ksize) * 8 / (ksize * ksize - 1)
    lap = cv2.filter2D(image.astype(np.float64), -1, kernel)
    enhanced = np.clip(np.rint(image - weight * lap), 0, 255).astype(np.uint8)
    return enhanced, _to_display(lap)


def sobel_gradient(image: np.ndarray, ksize: int = 3
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Gradiente de Sobel: derivadas Gx (horizontal) e Gy (vertical) e magnitude
    M = √(Gx² + Gy²), que destaca as bordas. O OpenCV aceita ksize 3, 5 ou 7.
    Imagens coloridas são convertidas para cinza antes (o gradiente é calculado sobre a intensidade).

    Retorna (magnitude, Gx, Gy), todas reescaladas para [0, 255], e a magnitude máxima real.
    Em Gx e Gy, cinza médio = derivada zero; claro = positiva; escuro = negativa.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # Gx e Gy reescalados de forma simétrica, para que zero vire 128
    limit = max(np.abs(gx).max(), np.abs(gy).max()) or 1
    gx_display = np.rint(gx / limit * 127.5 + 127.5).astype(np.uint8)
    gy_display = np.rint(gy / limit * 127.5 + 127.5).astype(np.uint8)

    return _to_display(magnitude), gx_display, gy_display, float(magnitude.max())