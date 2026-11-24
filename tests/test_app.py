from pathlib import Path
import io
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cerebro_rag import app


def png_valido() -> bytes:
    from PIL import Image

    salida = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(salida, format="PNG")
    return salida.getvalue()


def test_limpiar_nombre_normaliza_y_acota():
    assert app.limpiar_nombre("  Axel \n  Pérez\t") == "Axel Pérez"
    assert app.limpiar_nombre(None) == ""
    assert len(app.limpiar_nombre("a" * 200)) == app.MAX_NOMBRE


def test_personalizar_incluye_nombre_y_lo_escapa():
    texto = app.personalizar("Respuesta [S1]", "Axel")
    assert texto.startswith("**Axel**,") and texto.endswith("Respuesta [S1]")
    peligroso = app.personalizar("R", "<b>x</b> [a](http://x) $1$")
    assert "<b>" not in peligroso.replace("\\<b\\>", "")
    assert "[a](" not in peligroso


def test_personalizar_sin_nombre_no_cambia_la_respuesta():
    assert app.personalizar("Respuesta", "") == "Respuesta"
    assert app.personalizar("Respuesta", "   ") == "Respuesta"


def test_saludo_inicial_con_y_sin_nombre():
    assert "Axel" in app.saludo_inicial("Axel")
    assert "nombre" in app.saludo_inicial("")


def test_guardar_buscar_y_quitar_logo(tmp_path):
    assert app.buscar_logo(tmp_path) is None
    ruta = app.guardar_logo(png_valido(), "mi empresa.PNG", tmp_path)
    assert ruta.name == "logo.png" and app.buscar_logo(tmp_path) == ruta
    # Un logo nuevo con otra extension reemplaza al anterior.
    from PIL import Image
    salida = io.BytesIO()
    Image.new("RGB", (4, 4)).save(salida, format="JPEG")
    app.guardar_logo(salida.getvalue(), "otro.jpg", tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["logo.jpg"]
    app.quitar_logo(tmp_path)
    assert app.buscar_logo(tmp_path) is None


@pytest.mark.parametrize("nombre,contenido,mensaje", [
    ("logo.gif", b"GIF89a", "PNG, JPG o WEBP"),
    ("logo.png", b"no soy una imagen", "no es una imagen"),
    ("logo.png", b"0" * (app.MAX_BYTES_LOGO + 1), "2 MB"),
], ids=["extension", "no_imagen", "demasiado_grande"])
def test_guardar_logo_rechaza_archivos_invalidos(tmp_path, nombre, contenido, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        app.guardar_logo(contenido, nombre, tmp_path)
    assert app.buscar_logo(tmp_path) is None
