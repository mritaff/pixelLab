import cv2
import numpy as np

def decompose_rgb(image, channel: str):

    b, g, r = cv2.split(image)
    null_matrix = np.zeros_like(b)
    format = {
        "r": [null_matrix, null_matrix, r],
        "g": [null_matrix, g, null_matrix],
        "b": [b, null_matrix, null_matrix]
    }

    processed_image = cv2.merge(format[channel.lower()])
    return processed_image

def decompose_hsv(image, channel: str):

    imagem_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(imagem_hsv)
    channels = {
        "h": h,
        "s": s,
        "v": v
    }

    return channels[channel.lower()]