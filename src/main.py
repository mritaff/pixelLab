import os
import sys


def selftest() -> None:
    try:
        import numpy as np

        from core.paths import resource_path
        from core.processes import PROCESSES

        threshold = next(process for process in PROCESSES if process.name == "Limiarização")
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        result = threshold.apply(image)
        if result.image is None or result.image.dtype != np.uint8:
            raise RuntimeError("O processo de limiarização não gerou uma imagem uint8.")
        for asset in ("assets/icon.png", "assets/flower.png"):
            if not os.path.exists(resource_path(asset)):
                raise FileNotFoundError(f"Recurso ausente: {asset}")
    except Exception as error:
        print(f"Selftest falhou: {error}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        selftest()

    from gui.app import App

    App().mainloop()
