"""Pruebas de los cinco documentos del conjunto v1.0."""

import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from cerebro_rag.conversion import convertir_archivo  # noqa: E402


@pytest.mark.parametrize("nombre,esperado", [
    ("codigo_etica_extracto.txt", "Artículo 2"),
    ("distintivo_digital_extracto.md", "Distintivo Digital"),
    ("glosario_comercio.json", "Tienda virtual"),
    ("requisitos_tienda.csv", "CE-06-a"),
    ("lfpc_extracto.pdf", "Consumidor"),
])
def test_convierte_archivos_reales(nombre, esperado, tmp_path):
    salida = convertir_archivo(RAIZ / "data" / nombre, tmp_path)
    texto = salida.read_text(encoding="utf-8")
    assert salida.suffix == ".md"
    assert f"`{nombre}`" in texto
    assert esperado.casefold() in texto.casefold()


def test_rechaza_formatos_no_soportados(tmp_path):
    archivo = tmp_path / "archivo.exe"
    archivo.write_bytes(b"contenido de prueba")
    with pytest.raises(ValueError, match="Formato no admitido"):
        convertir_archivo(archivo, tmp_path)


def test_rechaza_archivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        convertir_archivo(tmp_path / "no_existe.txt", tmp_path)
