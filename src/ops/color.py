import cv2
import numpy as np

def is_grayscale(image) -> bool:
    """
    Retorna False se a PNG tem informação de cor (vale habilitar as funções RGB)
    e True se ela é em escala de cinza, mesmo que esteja salva com 3 ou 4 canais.
    """

    # 1 canal: (H, W) ou (H, W, 1)
    if image.ndim == 2 or image.shape[2] == 1:
        return True

    # 3 ou 4 canais (BGR / BGRA): ignora o alpha e compara B, G e R
    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    return (np.array_equal(b, g) and np.array_equal(g, r))

def decompose_rgb(image, channel: str):
    """
    Recebe uma imagem e um canal entre {"R", "G", "B"}.
    Retorna uma imagem apenas com o canal selecionado.
    """
    b, g, r = cv2.split(image)
    null_matrix = np.zeros_like(b)  # cria uma matriz de zeros do mesmo tamanho da imagem
    format = {
        "r": [null_matrix, null_matrix, r],
        "g": [null_matrix, g, null_matrix],
        "b": [b, null_matrix, null_matrix]
    }

    processed_image = cv2.merge(format[channel.lower()])
    return processed_image

def decompose_hsv(image, channel: str):
    """
    Recebe uma imagem e um canal entre {"H", "S", "V"}.
    Retorna uma imagem apenas com o canal selecionado.
    """
    imagem_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(imagem_hsv)
    channels = {
        "h": h,
        "s": s,
        "v": v
    }

    return channels[channel.lower()]