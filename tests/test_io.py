import cv2
import numpy as np
import pytest
import struct
import zlib

from core.io import load_image, save_image


def write_encoded(path, image):
    success, encoded = cv2.imencode(path.suffix, image)
    assert success
    encoded.tofile(path)


def write_gray_alpha_png(path, image):
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    height, width = image.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, 8, 4, 0, 0, 0)
    rows = b"".join(b"\0" + image[y].tobytes() for y in range(height))
    payload = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    path.write_bytes(payload)


def test_load_and_save_png_with_unicode_paths(tmp_path):
    folder = tmp_path / "João" / "Área de Trabalho"
    folder.mkdir(parents=True)
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    color = np.stack((gray, gray + 20, gray + 40), axis=2)

    for name, image in (("cinza.png", gray), ("cor.png", color)):
        path = folder / name
        save_image(str(path), image)
        np.testing.assert_array_equal(load_image(str(path)), image)


def test_load_two_channel_grayscale_alpha_as_gray(tmp_path):
    path = tmp_path / "João" / "cinza_alpha.png"
    path.parent.mkdir()
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    gray_alpha = np.stack((gray, np.full_like(gray, 128)), axis=2)
    write_gray_alpha_png(path, gray_alpha)
    np.testing.assert_array_equal(load_image(str(path)), gray)


@pytest.mark.parametrize("channels", [1, 3])
def test_load_16_bit_png_scales_to_uint8(tmp_path, channels):
    path = tmp_path / "João" / f"16bit_{channels}.png"
    path.parent.mkdir(exist_ok=True)
    base = np.array([[0, 257, 32768, 65535], [1000, 12000, 48000, 64000]], dtype=np.uint16)
    image = base if channels == 1 else np.stack((base, base // 2, base), axis=2)
    write_encoded(path, image)

    result = load_image(str(path))
    expected = np.rint(image.astype(np.float32) / 257).astype(np.uint8)
    if channels == 3:
        expected = expected[:, :, :3]
        if np.array_equal(expected[:, :, 0], expected[:, :, 1]) and np.array_equal(
                expected[:, :, 1], expected[:, :, 2]):
            expected = expected[:, :, 0]
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.uint8


def test_save_rejects_unknown_extension(tmp_path):
    with pytest.raises(ValueError, match="Formato não suportado"):
        save_image(str(tmp_path / "imagem.bmp"), np.zeros((2, 2), dtype=np.uint8))
