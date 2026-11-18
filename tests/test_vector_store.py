"""Pruebas de la base vectorial.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from cerebro_rag import embeddings as e
from cerebro_rag import vector_store as v


@pytest.fixture
def datos():
    fuentes, fragmentos = [], []
    for i, (markdown, (archivo, titulo)) in enumerate(e.DOCUMENTOS.items()):
        texto = f"{titulo}\nArticulo 1\n\nTexto de prueba {i}."
        seccion = "Articulo 1"
        fuentes.append({
            "archivo": archivo, "markdown": markdown, "titulo": titulo,
            "sha256_md": e.sha256(texto), "notas_documento": "Material sintetico de prueba.",
            "secciones": 1,
        })
        vector = [0.0] * e.DIMENSION
        vector[i] = 1.0
        fragmentos.append({
            "id": e.sha256(f"{archivo}\n{seccion}\n1\n{texto}"),
            "archivo": archivo, "markdown": markdown, "seccion": seccion,
            "parte": 1, "total_partes": 1, "texto": texto, "tokens": 50,
            "vector": vector,
        })
    return {
        "version": 1, "modelo": e.MODELO, "revision": e.REVISION,
        "dimension": e.DIMENSION, "normalizados": True,
        "max_tokens": e.MAX_TOKENS, "solapamiento_palabras": e.SOLAPAMIENTO,
        "fuentes": fuentes, "fragmentos": fragmentos,
    }


class ColeccionSimulada:
    """Doble de prueba: no demuestra que Chroma este instalado o funcione."""
    def __init__(self, **kwargs):
        self.name = kwargs["name"]
        self.metadata = copy.deepcopy(kwargs["metadata"])
        self.configuration = copy.deepcopy(kwargs["configuration"])
        assert kwargs["embedding_function"] is None
        self.filas = {}

    def count(self):
        return len(self.filas)

    def modify(self, *, metadata):
        self.metadata = copy.deepcopy(metadata)

    def get(self, *, include):
        # Orden inverso para comprobar que no se supone un orden de lectura.
        ids = list(reversed(self.filas))
        return {
            "ids": ids,
            "documents": [self.filas[i][0] for i in ids],
            "metadatas": [self.filas[i][1] for i in ids],
            "embeddings": [self.filas[i][2] for i in ids],
        }

    def upsert(self, *, ids, documents, metadatas, embeddings):
        for i, doc, meta, vector in zip(ids, documents, metadatas, embeddings, strict=True):
            self.filas[i] = (doc, copy.deepcopy(meta), list(vector))

    def delete(self, *, ids):
        for i in ids:
            del self.filas[i]

    def query(self, *, query_embeddings, n_results, include):
        pregunta = np.array(query_embeddings[0])
        orden = sorted(self.filas, key=lambda i: -np.dot(self.filas[i][2], pregunta))[:n_results]
        return {
            "ids": [orden], "documents": [[self.filas[i][0] for i in orden]],
            "metadatas": [[self.filas[i][1] for i in orden]],
            "distances": [[1.0 - float(np.dot(self.filas[i][2], pregunta)) for i in orden]],
        }


class ClienteSimulado:
    def __init__(self):
        self.coleccion = None

    def get_or_create_collection(self, **kwargs):
        if self.coleccion is None:
            self.coleccion = ColeccionSimulada(**kwargs)
        return self.coleccion


@pytest.fixture
def coleccion(datos):
    return v.sincronizar(datos, ClienteSimulado())


def test_prepara_sin_perder_referencias(datos):
    fragmentos, metas, matriz = v.preparar_registros(datos)
    assert matriz.shape == (5, 384)
    assert len(fragmentos) == len(metas) == 5
    assert all(m["notas_documento"] == "Material sintetico de prueba." for m in metas)
    assert all(m["archivo"] == f["archivo"] for f, m in zip(fragmentos, metas))


def test_firma_no_depende_del_orden_de_claves(datos):
    assert v.firma(datos) == v.firma(dict(reversed(list(datos.items()))))


@pytest.mark.parametrize("caso", ["modelo", "dimension", "fuentes", "id", "origen", "cero"])
def test_rechaza_datos_incompatibles(datos, caso):
    if caso == "modelo":
        datos["modelo"] = "otro/modelo"
    elif caso == "dimension":
        datos["dimension"] = 10
    elif caso == "fuentes":
        datos["fuentes"].pop()
    elif caso == "id":
        datos["fragmentos"][0]["id"] = "no-corresponde"
    elif caso == "origen":
        datos["fragmentos"][0]["archivo"] = "evaluacion.csv"
    else:
        datos["fragmentos"][0]["vector"] = [0.0] * 384
    with pytest.raises(ValueError):
        v.preparar_registros(datos)


def test_verifica_textos_vectores_y_metadatos(coleccion, datos):
    v.verificar_coleccion(coleccion, datos)


def test_detecta_texto_guardado_alterado(coleccion, datos):
    i = next(iter(coleccion.filas))
    _, meta, vector = coleccion.filas[i]
    coleccion.filas[i] = ("Texto alterado", meta, vector)
    with pytest.raises(ValueError, match="no coinciden"):
        v.verificar_coleccion(coleccion, datos)


def test_detecta_base_desactualizada(coleccion, datos):
    datos["fuentes"][0]["notas_documento"] += " Cambio."
    with pytest.raises(ValueError, match="desactualizada"):
        v.verificar_coleccion(coleccion, datos)


def test_bloquea_carga_incompleta(coleccion, datos):
    coleccion.metadata["lista"] = False
    with pytest.raises(ValueError, match="incompleta"):
        v.verificar_coleccion(coleccion, datos)


def test_rechaza_metrica_incorrecta(coleccion, datos):
    coleccion.configuration["hnsw"]["space"] = "l2"
    with pytest.raises(ValueError, match="coseno"):
        v.verificar_coleccion(coleccion, datos)


def test_sincronizacion_sin_duplicados_y_sin_obsoletos(datos):
    cliente = ClienteSimulado()
    c = v.sincronizar(datos, cliente)
    assert v.sincronizar(datos, cliente).count() == 5
    f = datos["fragmentos"][0]
    anterior = f["id"]
    f["texto"] += " Modificacion de prueba."
    f["id"] = e.sha256(f"{f['archivo']}\n{f['seccion']}\n{f['parte']}\n{f['texto']}")
    v.sincronizar(datos, cliente)
    assert c.count() == 5
    assert anterior not in c.filas
    v.verificar_coleccion(c, datos)


def test_adapta_distancia_y_conserva_referencia(coleccion, datos):
    f = datos["fragmentos"][2]
    resultados = v.buscar_vector(coleccion, f["vector"])
    assert resultados[0]["id"] == f["id"]
    assert resultados[0]["similitud"] == pytest.approx(1.0)
    assert resultados[0]["metadatos"]["archivo"] == f["archivo"]
    assert len(resultados) == 3


def test_rechaza_limite_de_resultados_invalido(coleccion, datos):
    with pytest.raises(ValueError, match="entero positivo"):
        v.buscar_vector(coleccion, datos["fragmentos"][0]["vector"], limite=0)


@pytest.fixture
def cliente_real(tmp_path):
    pytest.importorskip("chromadb", reason="Instala chromadb para ejecutar la integracion real")
    return v.abrir_cliente(tmp_path / "chroma")


def test_chroma_real_guarda_textos_vectores_y_referencias(cliente_real, datos):
    c = v.sincronizar(datos, cliente_real)
    v.verificar_coleccion(c, datos)
    assert c.count() == 5


def test_chroma_real_carga_repetida_no_duplica(cliente_real, datos):
    v.sincronizar(datos, cliente_real)
    c = v.sincronizar(datos, cliente_real)
    assert c.count() == 5


def test_chroma_real_recupera_vector_conocido(cliente_real, datos):
    c = v.sincronizar(datos, cliente_real)
    f = datos["fragmentos"][3]
    resultado = v.buscar_vector(c, f["vector"])[0]
    assert resultado["id"] == f["id"]
    assert resultado["similitud"] == pytest.approx(1.0, abs=1e-5)


def test_chroma_real_reemplaza_registros_obsoletos(cliente_real, datos):
    c = v.sincronizar(datos, cliente_real)
    f = datos["fragmentos"][0]
    anterior = f["id"]
    f["texto"] += " Cambio."
    f["id"] = e.sha256(f"{f['archivo']}\n{f['seccion']}\n{f['parte']}\n{f['texto']}")
    c = v.sincronizar(datos, cliente_real)
    assert anterior not in c.get(include=[])["ids"]
    assert c.count() == 5
    v.verificar_coleccion(c, datos)


def test_chroma_real_persiste_entre_procesos(tmp_path, datos):
    pytest.importorskip("chromadb", reason="Instala chromadb para ejecutar la integracion real")
    entrada = tmp_path / "prueba.json"
    entrada.write_text(json.dumps(datos), encoding="utf-8")
    base = tmp_path / "persistencia"
    entorno = {**os.environ, "PYTHONPATH": str(RAIZ / "src"), "PYTHONIOENCODING": "utf-8"}
    prefijo = (
        "import json,sys; from pathlib import Path; "
        "from cerebro_rag import vector_store as v; "
        "d=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')); "
        "c=v.abrir_cliente(Path(sys.argv[2])); "
    )
    # El proceso escritor termina ANTES de abrir el lector.
    for accion in [
        "v.sincronizar(d,c); print('ESCRITURA_OK')",
        "col=v.obtener_coleccion(c); v.verificar_coleccion(col,d); print('LECTURA_OK')",
    ]:
        resultado = subprocess.run(
            [sys.executable, "-c", prefijo + accion, str(entrada), str(base)],
            capture_output=True, text=True, encoding="utf-8", env=entorno, timeout=60,
        )
        assert resultado.returncode == 0, resultado.stdout + resultado.stderr
        assert "_OK" in resultado.stdout


def test_base_real_del_proyecto_coincide_con_vectores_generados():
    pytest.importorskip("chromadb", reason="Instala chromadb para verificar tu base")
    if not e.SALIDA.is_file() or not v.BASE.is_dir():
        pytest.skip("Ejecuta vector_store.py despues de generar vectores.json")
    datos_reales = e.leer_vectores()
    coleccion = v.obtener_coleccion(v.abrir_cliente())
    v.verificar_coleccion(coleccion, datos_reales)
