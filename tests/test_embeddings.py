"""Pruebas del entregable 1.2, sin descargar modelos ni llamar a una API.

Las pruebas unitarias usan un tokenizer simulado (no mide tokens E5).
La prueba final revisa vectores reales solo si embeddings.py ya los genero.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from cerebro_rag import embeddings as e  # noqa: E402


class TokenizerPrueba:
    """Un caracter por token para probar limites, no la calidad del modelo."""

    def encode(self, texto, add_special_tokens=True, truncation=False):
        assert not truncation
        return list(range(len(texto) + (2 if add_special_tokens else 0)))


@pytest.mark.parametrize("nombre,cantidad", [
    ("codigo_etica_extracto_txt.md", 15),
    ("distintivo_digital_extracto_md.md", 15),
    ("glosario_comercio_json.md", 10),
    ("lfpc_extracto_pdf.md", 13),
    ("requisitos_tienda_csv.md", 14),
])
def test_secciones_de_documentos_reales(nombre, cantidad):
    ruta = e.ENTRADA / nombre
    if not ruta.is_file():
        pytest.skip("Ejecuta conversion.py para comprobar el corpus real")
    notas, secciones = e.separar_secciones(ruta.read_text(encoding="utf-8-sig"))
    assert len(secciones) == cantidad
    assert "Archivo de origen" in notas
    assert all(titulo.strip() and cuerpo.strip() for titulo, cuerpo in secciones)
    assert all("Extracto no oficial para pruebas acad" not in cuerpo for _, cuerpo in secciones)


def test_reconoce_txt_y_markdown_sin_mezclar_capitulos():
    texto = (
        "Aviso editorial\nCapitulo I\nArticulo 1. Objeto\nTexto A\n"
        "Capitulo II\n### ARTÍCULO 2\nTexto B\n"
    )
    notas, secciones = e.separar_secciones(texto)
    assert notas == "Aviso editorial"
    assert secciones == [("Articulo 1. Objeto", "Texto A"), ("ARTÍCULO 2", "Texto B")]


def test_no_elimina_el_cuerpo_del_articulo_entre_paginas():
    texto = (
        "### ARTÍCULO 32\nParrafo antes.\n"
        "Cerebro RAG | Extracto no oficial para pruebas académicas Página 1\n"
        "Parrafo despues.\n"
    )
    _, secciones = e.separar_secciones(texto)
    assert secciones[0][1] == "Parrafo antes.\nParrafo despues."


def test_rechaza_texto_sin_secciones():
    with pytest.raises(ValueError, match="No se encontraron"):
        e.separar_secciones("Solo introduccion")


def test_rechaza_seccion_vacia():
    with pytest.raises(ValueError, match="Seccion vacia"):
        e.separar_secciones("Articulo 1\nArticulo 2\nContenido")


def test_fragmentos_respetan_limite_y_conservan_todas_las_palabras():
    palabras = [f"palabra{numero:03}" for numero in range(100)]
    partes = e.dividir_seccion(" ".join(palabras), "Titulo\n", TokenizerPrueba(), 120, 2)
    assert len(partes) > 1
    assert all(e.contar_tokens(TokenizerPrueba(), "passage: Titulo\n" + p) <= 120 for p in partes)
    assert {p for parte in partes for p in parte.split()} == set(palabras)
    assert all(a.split()[-2:] == b.split()[:2] for a, b in zip(partes, partes[1:]))


def test_fragmento_corto_no_se_modifica():
    texto = "Primer parrafo.\n\nSegundo parrafo."
    assert e.dividir_seccion(texto, "Titulo\n", TokenizerPrueba()) == [texto]


def test_rechaza_palabra_que_no_cabe():
    with pytest.raises(ValueError, match="excede"):
        e.dividir_seccion("X" * 1000, "Titulo\n", TokenizerPrueba())


@pytest.fixture
def corpus_minimo(tmp_path):
    for nombre, (original, _) in e.DOCUMENTOS.items():
        (tmp_path / nombre).write_text(
            f"**Archivo de origen:** `{original}`\n\nArticulo 1\nTexto de prueba.",
            encoding="utf-8",
        )
    # No debe entrar ni siquiera cuando se coloca junto a los Markdown.
    (tmp_path / "evaluacion.csv").write_text("RESPUESTA_SECRETA", encoding="utf-8")
    (tmp_path / "FUENTES.md").write_text("RESPUESTA_SECRETA", encoding="utf-8")
    return tmp_path


def test_ids_estables_y_exclusion_de_archivos_ajenos(corpus_minimo):
    fuentes, fragmentos = e.preparar_fragmentos(TokenizerPrueba(), corpus_minimo)
    _, repetidos = e.preparar_fragmentos(TokenizerPrueba(), corpus_minimo)
    assert len(fuentes) == len(fragmentos) == 5
    assert fragmentos == repetidos
    assert len({f["id"] for f in fragmentos}) == 5
    assert all("RESPUESTA_SECRETA" not in f["texto"] for f in fragmentos)
    assert all(f["tokens"] <= e.MAX_TOKENS for f in fragmentos)


def test_exige_los_cinco_archivos(tmp_path):
    with pytest.raises(FileNotFoundError, match="Faltan Markdown"):
        e.preparar_fragmentos(TokenizerPrueba(), tmp_path)


def test_detecta_origen_equivocado(corpus_minimo):
    nombre = next(iter(e.DOCUMENTOS))
    (corpus_minimo / nombre).write_text("Articulo 1\nTexto", encoding="utf-8")
    with pytest.raises(ValueError, match="referencia al original"):
        e.preparar_fragmentos(TokenizerPrueba(), corpus_minimo)


def test_acepta_vectores_normalizados():
    matriz = np.zeros((2, e.DIMENSION), dtype=np.float32)
    matriz[:, 0] = 1
    assert e.validar_vectores(matriz, 2).shape == (2, e.DIMENSION)


@pytest.mark.parametrize("caso", ["dimension", "nan", "infinito", "cero", "norma"])
def test_rechaza_vectores_invalidos(caso):
    matriz = np.zeros((1, e.DIMENSION), dtype=np.float32)
    matriz[0, 0] = 1
    if caso == "dimension":
        matriz = matriz[:, :10]
    elif caso == "nan":
        matriz[0, 0] = np.nan
    elif caso == "infinito":
        matriz[0, 0] = np.inf
    elif caso == "cero":
        matriz[0, 0] = 0
    else:
        matriz[0, 0] = 2
    with pytest.raises(ValueError):
        e.validar_vectores(matriz, 1)


def test_detecta_markdown_modificado(corpus_minimo):
    fuentes, fragmentos = e.preparar_fragmentos(TokenizerPrueba(), corpus_minimo)
    vector = [1.0] + [0.0] * (e.DIMENSION - 1)  # Sintetico: solo prueba del formato.
    for f in fragmentos:
        f["vector"] = vector
    datos = {
        "version": 1, "modelo": e.MODELO, "revision": e.REVISION,
        "dimension": e.DIMENSION, "max_tokens": e.MAX_TOKENS,
        "solapamiento_palabras": e.SOLAPAMIENTO,
        "fuentes": fuentes, "fragmentos": fragmentos,
    }
    archivo = corpus_minimo / "vectores.json"
    archivo.write_text(json.dumps(datos), encoding="utf-8")
    assert len(e.leer_vectores(archivo, corpus_minimo)["fragmentos"]) == 5
    nombre = next(iter(e.DOCUMENTOS))
    with (corpus_minimo / nombre).open("a", encoding="utf-8") as f:
        f.write("\nCambio posterior")
    with pytest.raises(ValueError, match="Cambio un Markdown"):
        e.leer_vectores(archivo, corpus_minimo)


def test_archivo_de_vectores_generado():
    if not e.SALIDA.is_file():
        pytest.skip("Falta generar vectores reales con embeddings.py")
    datos = e.leer_vectores()
    assert sum(f["secciones"] for f in datos["fuentes"]) == 67
    assert len(datos["fragmentos"]) >= 67
    assert {f["archivo"] for f in datos["fragmentos"]} == {d[0] for d in e.DOCUMENTOS.values()}
    assert all(0 < f["tokens"] <= e.MAX_TOKENS for f in datos["fragmentos"])
    assert all(f["texto"].strip() and f["seccion"] for f in datos["fragmentos"])
