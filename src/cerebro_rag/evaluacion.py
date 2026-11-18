"""Evalua recuperacion Top-3 del corpus Cerebro RAG sin usar OpenAI.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

# Se puede ejecutar directamente desde VS Code o importar como modulo.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cerebro_rag import embeddings as e
from cerebro_rag import vector_store as v

ENTRADA = e.RAIZ / "evaluacion.csv"
SALIDA = e.RAIZ / "resultados_recuperacion.csv"

# Referencias exactas del conjunto de evaluacion v1. Cada tupla es
# (archivo ORIGINAL, seccion indexada), no el nombre del Markdown generado.
ESPERADAS = {
    "P01": [("lfpc_extracto.pdf", "ARTÍCULO 77")],
    "P02": [("lfpc_extracto.pdf", "ARTÍCULO 78")],
    "P03": [("lfpc_extracto.pdf", "ARTÍCULO 83")],
    "T01": [("codigo_etica_extracto.txt", "Artículo 2. Ámbito de Aplicación")],
    "T02": [("codigo_etica_extracto.txt", "Artículo 7. Términos y condiciones")],
    "T03": [("codigo_etica_extracto.txt", "Artículo 9. Publicidad digital responsable")],
    "C01": [("requisitos_tienda.csv", "Registro CE-06-k")],
    "C02": [("requisitos_tienda.csv", "Registro CE-06-l")],
    "C03": [("requisitos_tienda.csv", "Registro CE-06-n")],
    "J01": [("glosario_comercio.json", "CE-03-10 - Tienda virtual (fracción X)")],
    "J02": [("glosario_comercio.json", "CE-03-09 - Plataforma de comercio electrónico (fracción IX)")],
    "J03": [("glosario_comercio.json", "CE-03-08 - Publicidad (fracción VIII)")],
    "M01": [("distintivo_digital_extracto.md", "Artículo 9")],
    "M02": [("distintivo_digital_extracto.md", "Artículo 25")],
    "M03": [("distintivo_digital_extracto.md", "Artículo 15")],
    "X01": [
        ("requisitos_tienda.csv", "Registro CE-06-e"),
        ("lfpc_extracto.pdf", "ARTÍCULO 78"),
    ],
    "X02": [
        ("codigo_etica_extracto.txt", "Artículo 8. Principio de legalidad"),
        ("lfpc_extracto.pdf", "ARTÍCULO 32"),
    ],
}
SIN_EVIDENCIA = {"N01", "N02", "N03"}
COLUMNAS = ["id", "tipo", "pregunta", "esperadas", "recuperadas_top3",
            "coincidencias", "total_esperadas", "cobertura_completa_top3",
            "top1_correcto", "observacion"]


def leer_preguntas() -> list[dict[str, str]]:
    with ENTRADA.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        necesarias = {"id", "pregunta", "tipo", "archivos_esperados"}
        if not necesarias.issubset(set(lector.fieldnames or [])):
            raise ValueError("evaluacion.csv no contiene las columnas esperadas")
        preguntas = list(lector)

    ids = [fila["id"] for fila in preguntas]
    requeridos = set(ESPERADAS) | SIN_EVIDENCIA
    if len(ids) != 20 or len(set(ids)) != 20 or set(ids) != requeridos:
        raise ValueError("La evaluacion debe contener exactamente las 20 preguntas de la version 1")

    for fila in preguntas:
        ident = fila["id"]
        if not fila["pregunta"].strip():
            raise ValueError(f"Pregunta vacia: {ident}")
        tipo = fila["tipo"]
        if ident in SIN_EVIDENCIA:
            if tipo != "sin_evidencia":
                raise ValueError(f"Tipo incorrecto para {ident}")
        elif tipo not in {"documental", "registro_csv", "registro_json", "multifuente"}:
            raise ValueError(f"Tipo incorrecto para {ident}")
        if ident in ESPERADAS:
            archivos = {x.strip() for x in fila["archivos_esperados"].split(";") if x.strip()}
            if archivos != {archivo for archivo, _ in ESPERADAS[ident]}:
                raise ValueError(f"Los archivos esperados no coinciden para {ident}")
    return preguntas


def revisar_referencias(datos: dict) -> None:
    disponibles = {(f["archivo"], f["seccion"]) for f in datos["fragmentos"]}
    faltantes = [(ident, ref) for ident, refs in ESPERADAS.items()
                 for ref in refs if ref not in disponibles]
    if faltantes:
        raise ValueError(f"Faltan referencias esperadas en vectores.json: {faltantes}")


def evaluar(preguntas: list[dict[str, str]], matriz, coleccion) -> list[dict[str, str]]:
    filas: list[dict[str, str]] = []
    for fila, vector in zip(preguntas, matriz, strict=True):
        resultados = v.buscar_vector(coleccion, vector, limite=3)
        recuperadas = [(r["metadatos"]["archivo"], r["metadatos"]["seccion"])
                       for r in resultados]
        esperadas = ESPERADAS.get(fila["id"], [])
        coincidencias = sum(referencia in recuperadas for referencia in esperadas)
        sin_evidencia = fila["id"] in SIN_EVIDENCIA
        top1 = bool(esperadas and recuperadas and recuperadas[0] == esperadas[0])
        def etiqueta(ref) -> str:
            return f"{ref[0]} | {ref[1]}"
        filas.append({
            "id": fila["id"],
            "tipo": fila["tipo"],
            "pregunta": fila["pregunta"],
            "esperadas": "; ".join(map(etiqueta, esperadas)),
            "recuperadas_top3": "; ".join(map(etiqueta, recuperadas)),
            "coincidencias": "" if sin_evidencia else str(coincidencias),
            "total_esperadas": "" if sin_evidencia else str(len(esperadas)),
            "cobertura_completa_top3": "NO APLICA" if sin_evidencia else (
                "SI" if coincidencias == len(esperadas) else "NO"
            ),
            "top1_correcto": "NO APLICA" if sin_evidencia or len(esperadas) != 1 else (
                "SI" if top1 else "NO"
            ),
            "observacion": (
                "Sin evidencia: revisar la RESPUESTA del LLM manualmente; "
                "la similitud no permite decidir si una respuesta esta respaldada."
            ) if sin_evidencia else (
                "Ambas referencias deben estar entre los tres resultados."
                if len(esperadas) > 1 else "Referencia esperada en la seccion correcta."
            ),
        })
    return filas


def guardar_y_resumir(filas: list[dict[str, str]]) -> None:
    temporal = SALIDA.with_suffix(".csv.tmp")
    try:
        with temporal.open("w", encoding="utf-8-sig", newline="") as salida:
            escritor = csv.DictWriter(salida, fieldnames=COLUMNAS)
            escritor.writeheader()
            escritor.writerows(filas)
        temporal.replace(SALIDA)
    finally:
        temporal.unlink(missing_ok=True)

    evaluables = [r for r in filas if r["id"] not in SIN_EVIDENCIA]
    simples = [r for r in evaluables if r["tipo"] != "multifuente"]
    acertadas = sum(r["cobertura_completa_top3"] == "SI" for r in evaluables)
    primer_lugar = sum(r["top1_correcto"] == "SI" for r in simples)
    print(f"Preguntas revisadas: {len(filas)}")
    print(f"Cobertura completa Top-3: {acertadas}/{len(evaluables)} preguntas con evidencia")
    print(f"Primer resultado correcto: {primer_lugar}/{len(simples)} preguntas de una sola referencia")
    print(f"Sin evidencia (requieren evaluacion de respuesta): {len(filas) - len(evaluables)}")
    print("Detalles:")
    for fila in filas:
        estado = fila["cobertura_completa_top3"]
        print(f"  {fila['id']}: {estado}")
    print(f"Archivo: {SALIDA.name}")
    print("NOTA: estas metricas miden recuperacion, no fidelidad de respuestas del LLM.")


def main() -> None:
    preguntas = leer_preguntas()
    datos = e.leer_vectores()
    revisar_referencias(datos)
    cliente = v.abrir_cliente()
    coleccion = v.obtener_coleccion(cliente)
    v.verificar_coleccion(coleccion, datos)

    print("Cargando modelo E5 local para evaluar 20 preguntas...")
    modelo = e.cargar_modelo(sin_red=True)
    textos = ["query: " + r["pregunta"].strip() for r in preguntas]
    if any(e.contar_tokens(modelo.tokenizer, t) > 512 for t in textos):
        raise ValueError("Al menos una pregunta supera el limite de 512 tokens")
    vectores = modelo.encode(
        textos, batch_size=8, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    matriz = e.validar_vectores(vectores, len(preguntas))
    guardar_y_resumir(evaluar(preguntas, matriz, coleccion))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"ERROR: {error}") from None
