"""Entregable 1.3: base Chroma persistente, local y sin embeddings automaticos.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Permite tanto importar el modulo como ejecutarlo directamente desde VS Code.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cerebro_rag import embeddings as e

BASE = e.ENTRADA / "chroma"
COLECCION = "cerebro_rag_v1"
CONFIGURACION = {"hnsw": {"space": "cosine"}}
IDENTIDAD = {
    "formato_cerebro": 1, "modelo": e.MODELO, "revision": e.REVISION,
    "dimension": e.DIMENSION, "metrica": "cosine",
}


def abrir_cliente(ruta: Path = BASE) -> Any:
    """Importacion tardia: las pruebas unitarias no requieren instalar Chroma."""
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(
        path=str(Path(ruta).resolve()),
        settings=Settings(anonymized_telemetry=False),
    )


def preparar_registros(datos: dict) -> tuple[list[dict], list[dict], np.ndarray]:
    """Valida y adapta el formato exacto del entregable 1.2, sin revectorizar."""
    if (datos.get("modelo"), datos.get("revision"), datos.get("dimension")) != (
        e.MODELO, e.REVISION, e.DIMENSION
    ):
        raise ValueError("Modelo, revision o dimension incompatibles")
    fuentes = {f["markdown"]: f for f in datos["fuentes"]}
    if len(datos["fuentes"]) != len(e.DOCUMENTOS) or set(fuentes) != set(e.DOCUMENTOS):
        raise ValueError("Se requieren las cinco fuentes del corpus")
    fragmentos = datos["fragmentos"]
    matriz = e.validar_vectores([f["vector"] for f in fragmentos], len(fragmentos))
    if len({f["id"] for f in fragmentos}) != len(fragmentos):
        raise ValueError("Identificadores repetidos")
    metadatos = []
    for f in fragmentos:
        if f["markdown"] not in e.DOCUMENTOS:
            raise ValueError("Fragmento ajeno al corpus")
        original = e.DOCUMENTOS[f["markdown"]][0]
        fuente = fuentes[f["markdown"]]
        if f["archivo"] != original or fuente["archivo"] != original:
            raise ValueError("Origen de fragmento incorrecto")
        if not f["texto"].strip() or not f["seccion"].strip():
            raise ValueError("Texto o seccion vacios")
        if not 1 <= f["parte"] <= f["total_partes"] or not 0 < f["tokens"] <= e.MAX_TOKENS:
            raise ValueError("Parte o longitud de fragmento incorrectas")
        identificador = e.sha256(
            f"{f['archivo']}\n{f['seccion']}\n{f['parte']}\n{f['texto']}"
        )
        if f["id"] != identificador:
            raise ValueError("El identificador no corresponde al contenido")
        metadatos.append({
            **{k: f[k] for k in ("archivo", "markdown", "seccion", "parte", "total_partes", "tokens")},
            "titulo_documento": fuente["titulo"],
            "notas_documento": fuente["notas_documento"],
            "sha256_md": fuente["sha256_md"],
        })
    return fragmentos, metadatos, matriz


def firma(datos: dict) -> str:
    """Huella del contenido, independiente de espacios del archivo JSON."""
    return e.sha256(json.dumps(datos, ensure_ascii=False, sort_keys=True, allow_nan=False))


def comprobar_identidad(coleccion: Any) -> None:
    meta = coleccion.metadata or {}
    if any(meta.get(k) != v for k, v in IDENTIDAD.items()):
        raise ValueError("La coleccion existente no pertenece a esta configuracion de Cerebro RAG")
    if (coleccion.configuration.get("hnsw") or {}).get("space") != "cosine":
        raise ValueError("La coleccion no utiliza distancia coseno")


def comprobar_registros(coleccion: Any, datos: dict) -> None:
    """Compara IDs, textos, metadatos y vectores; no basta con contar filas.

    Lee todos los registros porque el corpus es pequeno. No es un metodo de
    validacion para millones de registros ni una prueba de calidad semantica.
    """
    fragmentos, metadatos, matriz = preparar_registros(datos)
    guardados = coleccion.get(include=["documents", "metadatas", "embeddings"])
    indices = {identificador: i for i, identificador in enumerate(guardados["ids"])}
    if coleccion.count() != len(fragmentos) or set(indices) != {f["id"] for f in fragmentos}:
        raise ValueError("Faltan registros o hay registros sobrantes; ejecuta vector_store.py")
    for f, meta, vector in zip(fragmentos, metadatos, matriz, strict=True):
        i = indices[f["id"]]
        if guardados["documents"][i] != f["texto"] or guardados["metadatas"][i] != meta:
            raise ValueError("Texto o referencia almacenados no coinciden")
        recibido = np.asarray(guardados["embeddings"][i], dtype=np.float32)
        if recibido.shape != (e.DIMENSION,) or not np.allclose(recibido, vector, atol=1e-6, rtol=1e-6):
            raise ValueError("Los vectores almacenados no coinciden")


def sincronizar(datos: dict, cliente: Any) -> Any:
    """Upsert sin duplicados y elimina SOLO registros obsoletos de esta coleccion.

    Un indicador bloquea consultas si una carga falla a medias. No constituye
    una transaccion ni un bloqueo multiproceso; ejecutar las cargas en serie.
    """
    fragmentos, metadatos, matriz = preparar_registros(datos)
    coleccion = cliente.get_or_create_collection(
        name=COLECCION, embedding_function=None,
        configuration=CONFIGURACION,
        metadata={**IDENTIDAD, "lista": False},
    )
    comprobar_identidad(coleccion)
    anteriores = set(coleccion.get(include=[])["ids"])
    actuales = {f["id"] for f in fragmentos}
    meta = {**IDENTIDAD, "firma_corpus": firma(datos), "cantidad": len(fragmentos)}
    coleccion.modify(metadata={**meta, "lista": False})
    for inicio in range(0, len(fragmentos), 100):
        lote = fragmentos[inicio:inicio + 100]
        coleccion.upsert(
            ids=[f["id"] for f in lote],
            documents=[f["texto"] for f in lote],
            embeddings=matriz[inicio:inicio + 100].tolist(),
            metadatas=metadatos[inicio:inicio + 100],
        )
    obsoletos = sorted(anteriores - actuales)
    for inicio in range(0, len(obsoletos), 100):
        coleccion.delete(ids=obsoletos[inicio:inicio + 100])
    comprobar_registros(coleccion, datos)
    coleccion.modify(metadata={**meta, "lista": True})
    return coleccion


def verificar_coleccion(coleccion: Any, datos: dict) -> None:
    comprobar_identidad(coleccion)
    meta = coleccion.metadata or {}
    if meta.get("lista") is not True:
        raise ValueError("Carga incompleta; vuelve a ejecutar vector_store.py")
    if meta.get("firma_corpus") != firma(datos) or meta.get("cantidad") != len(datos["fragmentos"]):
        raise ValueError("La base esta desactualizada; vuelve a ejecutar vector_store.py")
    comprobar_registros(coleccion, datos)


def obtener_coleccion(cliente: Any) -> Any:
    # Chroma 1.5.9 devuelve objetos Collection en list_collections().
    if COLECCION not in {c.name for c in cliente.list_collections()}:
        raise FileNotFoundError("No existe la coleccion. Ejecuta vector_store.py sin opciones")
    return cliente.get_collection(name=COLECCION, embedding_function=None)


def buscar_vector(coleccion: Any, vector: Any, limite: int = 3) -> list[dict]:
    """Consulta con un vector E5 ya calculado; no usa query_texts de Chroma."""
    if not isinstance(limite, int) or isinstance(limite, bool) or limite <= 0:
        raise ValueError("El numero de resultados debe ser un entero positivo")
    comprobar_identidad(coleccion)
    if (coleccion.metadata or {}).get("lista") is not True:
        raise ValueError("Carga incompleta")
    consulta = e.validar_vectores([vector], 1)[0]
    cantidad = coleccion.count()
    if cantidad == 0:
        raise ValueError("La coleccion esta vacia")
    resultado = coleccion.query(
        query_embeddings=[consulta.tolist()], n_results=min(limite, cantidad),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": identificador, "texto": texto, "metadatos": meta,
         "similitud": float(np.clip(1.0 - distancia, -1.0, 1.0))}
        for identificador, texto, meta, distancia in zip(
            resultado["ids"][0], resultado["documents"][0],
            resultado["metadatas"][0], resultado["distances"][0], strict=True,
        )
    ]


def consultar(pregunta: str, coleccion: Any, sin_red: bool = False, limite: int = 3) -> list[dict]:
    if not pregunta.strip():
        raise ValueError("Escribe una pregunta no vacia")
    modelo = e.cargar_modelo(sin_red)
    entrada = "query: " + pregunta.strip()
    if e.contar_tokens(modelo.tokenizer, entrada) > 512:
        raise ValueError("La pregunta excede 512 tokens; acortala")
    vector = modelo.encode([entrada], normalize_embeddings=True, convert_to_numpy=True)
    return buscar_vector(coleccion, e.validar_vectores(vector, 1)[0], limite=limite)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--verificar", action="store_true", help="Lee y comprueba la base, sin cargarla de nuevo")
    grupo.add_argument("--consulta", help="Recupera tres fragmentos desde Chroma")
    parser.add_argument("--sin-red", action="store_true", help="Exige el modelo ya descargado para consultar")
    args = parser.parse_args()
    try:
        # Incluye comprobacion de huellas de los cinco Markdown del corpus.
        datos = e.leer_vectores()
        if (args.verificar or args.consulta is not None) and not BASE.exists():
            raise FileNotFoundError("No existe la base. Ejecuta vector_store.py sin opciones")
        cliente = abrir_cliente()
        if args.verificar or args.consulta is not None:
            coleccion = obtener_coleccion(cliente)
            verificar_coleccion(coleccion, datos)
        else:
            coleccion = sincronizar(datos, cliente)
        print(f"Base: {BASE.relative_to(e.RAIZ)}")
        print(f"Coleccion: {COLECCION}")
        print(f"Registros: {coleccion.count()} | dimensiones: {e.DIMENSION}")
        print("Verificacion de IDs, textos, referencias y vectores: OK")
        if args.consulta is not None:
            print("RECUPERACION EN CHROMA: no es respuesta del LLM ni garantiza evidencia suficiente.")
            for lugar, r in enumerate(consultar(args.consulta, coleccion, args.sin_red), start=1):
                m = r["metadatos"]
                print(f"\n{lugar}. {m['archivo']} | {m['seccion']} | parte {m['parte']}/{m['total_partes']}")
                print(f"Similitud: {r['similitud']:.4f} (no es una probabilidad de acierto)")
                print(r["texto"])
    except Exception as error:
        # Frontera de la CLI: no ocultar fallos de almacenamiento o dependencias.
        raise SystemExit(f"ERROR ({type(error).__name__}): {error}") from error


if __name__ == "__main__":
    main()
