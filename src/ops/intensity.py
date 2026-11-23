import cv2
import numpy as np

def threshold(image, value):
    """
    Aplica a limiarização.
    
    Parâmetros:
        image: Imagem de entrada (pode ser colorida ou escala de cinza)
        value: Limiar
    """
    
    if len(image.shape) == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image
        
    _, thresholded_image = cv2.threshold(gray_image, value, 255, cv2.THRESH_BINARY)
    
    return thresholded_image

def log_transformation(image, gain=1.0):
    """
    Aplica a transformação de intensidade logarítmica.
    Fórmula: s = c * log(1 + r)
    
    Parâmetros:
        image: Imagem de entrada (pode ser colorida ou escala de cinza)
        gain (c): Valor do ganho da transformação
    """
    # Converte a imagem para float32 e normaliza para o intervalo [0, 1]
    float_image = image.astype(np.float32) / 255.0
    
    # Aplica a transformação logarítmica usando np.log1p (que calcula log(1 + x) de forma precisa)
    transformed = gain * np.log1p(float_image)
    
    # Normaliza o resultado de volta para o intervalo [0, 255] e converte para uint8
    transformed = cv2.normalize(transformed, None, 0, 255, cv2.NORM_MINMAX)
    return transformed.astype(np.uint8)


def power_law_transformation(image, gain=1.0, gamma=1.0):
    """
    Aplica a transformação de intensidade de potência (Gamma).
    Fórmula: s = c * (r ^ gamma)
    
    Parâmetros:
        image: Imagem de entrada (pode ser colorida ou escala de cinza)
        gain (c): Valor do ganho da transformação
        gamma (gamma): Valor de gama
    """
    # Converte a imagem para float32 e normaliza para o intervalo [0, 1]
    float_image = image.astype(np.float32) / 255.0
    
    # Aplica a transformação de potência (Gamma)
    transformed = gain * np.power(float_image, gamma)
    
    # Limita os valores entre 0 e 1, escala para [0, 255] e converte para uint8
    transformed = np.clip(transformed, 0, 1) * 255.0
    return transformed.astype(np.uint8)