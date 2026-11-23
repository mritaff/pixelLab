import cv2
from core.io import open_file, show_image
from ops import color, intensity

image_path = open_file()

if image_path:
    image = cv2.imread(image_path)
    show_image(color.decompose_rgb(image, "G"))
else:
    print("Nenhuma imagem foi selecionada.")