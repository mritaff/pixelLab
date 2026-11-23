import cv2
import tkinter as tk
from tkinter import filedialog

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
