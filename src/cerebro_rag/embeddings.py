"""Entregable 1.2: fragmentos y embeddings locales del corpus v1.

Documentacion: https://huggingface.co/intfloat/multilingual-e5-small
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
ENTRADA = RAIZ / "data" / "converted"
SALIDA = ENTRADA / "vectores.json"
MODELO = "intfloat/multilingual-e5-small"
REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
DIMENSION = 384
MAX_TOKENS = 384  # Incluye titulo, seccion, prefijo y tokens especiales.
SOLAPAMIENTO = 25  # Palabras; solo entre partes de una misma seccion.

# Lista cerrada: nunca se recorren evaluacion.csv, FUENTES.md ni vectores.json.
# Se utiliza SOLO la representacion Markdown de cada documento original.
DOCUMENTOS = {
    "codigo_etica_extracto_txt.md": (
        "codigo_etica_extracto.txt", "Código de Ética en materia de Comercio Electrónico"
    ),
    "distintivo_digital_extracto_md.md": (
        "distintivo_digital_extracto.md", "Distintivo Digital Profeco: lineamientos"
    ),
    "glosario_comercio_json.md": (
        "glosario_comercio.json", "Código de Ética: artículo 3, definiciones"
    ),
    "lfpc_extracto_pdf.md": (
        "lfpc_extracto.pdf", "Ley Federal de Protección al Consumidor"
    ),
    "requisitos_tienda_csv.md": (
        "requisitos_tienda.csv", "Código de Ética: artículo 6, requisitos de tiendas"
    ),
}
ENCABEZADO = re.compile(
    r"^(?:#{1,6}\s+)?(Art[ií]culo\s+\d.*|Registro\s+CE-\S+.*|CE-\d{2}-\d{2}\s+-\s+.*)$",
    re.IGNORECASE,
)
CAPITULO = re.compile(r"^(?:#{1,6}\s+)?Cap[ií]tulo\s+", re.IGNORECASE)
PIE_PDF = re.compile(
    r"^Cerebro RAG\s*\|\s*Extracto no oficial para pruebas acad[eé]micas\s+P[aá]gina\s+\d+\s*$",
    re.IGNORECASE,
)


def sha256(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def separar_secciones(texto: str) -> tuple[str, list[tuple[str, str]]]:
    """Reconoce los encabezados del corpus, incluso los del TXT sin #.

    Los avisos iniciales se conservan como metadatos, no como fragmentos.
    Solo se elimina el pie editorial conocido; no se reescribe el contenido.
    """
    notas: list[str] = []
    secciones: list[tuple[str, str]] = []
    titulo: str | None = None
    lineas: list[str] = []
    encontrada = False

    def cerrar() -> None:
        if titulo is not None:
            cuerpo = "\n".join(lineas).strip()
            if not cuerpo:
                raise ValueError(f"Seccion vacia: {titulo}")
            secciones.append((titulo, cuerpo))

    for linea in texto.replace("\r\n", "\n").splitlines():
        limpia = linea.strip()
        if PIE_PDF.fullmatch(limpia):
            continue
        coincidencia = ENCABEZADO.fullmatch(limpia)
        if coincidencia:
            cerrar()
            titulo, lineas = coincidencia.group(1), []
            encontrada = True
        elif CAPITULO.match(limpia):
            cerrar()
            titulo, lineas = None, []
        elif titulo is not None:
            lineas.append(linea)
        elif not encontrada:
            notas.append(linea)
    cerrar()
    if not secciones:
        raise ValueError("No se encontraron articulos, registros o definiciones reconocibles")
    return "\n".join(notas).strip(), secciones


def contar_tokens(tokenizer: Any, texto: str) -> int:
    return len(tokenizer.encode(texto, add_special_tokens=True, truncation=False))


def dividir_seccion(
    cuerpo: str,
    cabecera: str,
    tokenizer: Any,
    max_tokens: int = MAX_TOKENS,
    solapamiento: int = SOLAPAMIENTO,
) -> list[str]:
    """Corta por palabras completas y mide con el tokenizer real del modelo.

    Mantiene el texto entre palabras (incluidos saltos de parrafo), nunca
    mezcla articulos y comprueba la longitud de CADA entrada con su prefijo.
    """
    if max_tokens < 8 or solapamiento < 0:
        raise ValueError("Limite de tokens o solapamiento no valido")
    palabras = list(re.finditer(r"\S+", cuerpo))
    if not palabras:
        raise ValueError("Seccion sin texto")
    partes: list[str] = []
    inicio = 0
    while inicio < len(palabras):
        def candidato(fin: int) -> str:
            return cuerpo[palabras[inicio].start():palabras[fin - 1].end()]

        # Busqueda del mayor intervalo que cabe; no se confia en truncation=True.
        menor, mayor, fin = inicio + 1, len(palabras), inicio
        while menor <= mayor:
            medio = (menor + mayor) // 2
            entrada = "passage: " + cabecera + candidato(medio)
            if contar_tokens(tokenizer, entrada) <= max_tokens:
                fin, menor = medio, medio + 1
            else:
                mayor = medio - 1
        if fin == inicio:
            raise ValueError("Una palabra o la cabecera excede el limite del modelo")
        parte = candidato(fin)
        if contar_tokens(tokenizer, "passage: " + cabecera + parte) > max_tokens:
            raise ValueError("El fragmento excede el limite; no se truncara silenciosamente")
        partes.append(parte)
        if fin == len(palabras):
            break
        inicio = max(inicio + 1, fin - solapamiento)
    return partes


def preparar_fragmentos(
    tokenizer: Any, carpeta: Path = ENTRADA
) -> tuple[list[dict], list[dict]]:
    carpeta = Path(carpeta)
    faltantes = [nombre for nombre in DOCUMENTOS if not (carpeta / nombre).is_file()]
    if faltantes:
        raise FileNotFoundError(
            "Faltan Markdown: " + ", ".join(faltantes)
            + ". Ejecuta primero python src/cerebro_rag/conversion.py"
        )
    fuentes: list[dict] = []
    fragmentos: list[dict] = []
    for nombre, (original, titulo) in DOCUMENTOS.items():
        texto = (carpeta / nombre).read_text(encoding="utf-8-sig")
        if not texto.startswith(f"**Archivo de origen:** `{original}`"):
            raise ValueError(f"No coincide la referencia al original en {nombre}")
        notas, secciones = separar_secciones(texto)
        fuentes.append({
            "archivo": original, "markdown": nombre, "titulo": titulo,
            "sha256_md": sha256(texto), "notas_documento": notas,
            "secciones": len(secciones),
        })
        for seccion, cuerpo in secciones:
            cabecera = f"{titulo}\n{seccion}\n\n"
            partes = dividir_seccion(cuerpo, cabecera, tokenizer)
            for numero, parte in enumerate(partes, start=1):
                contenido = cabecera + parte
                fragmentos.append({
                    "id": sha256(f"{original}\n{seccion}\n{numero}\n{contenido}"),
                    "archivo": original, "markdown": nombre,
                    "seccion": seccion, "parte": numero,
                    "total_partes": len(partes), "texto": contenido,
                    "tokens": contar_tokens(tokenizer, "passage: " + contenido),
                })
    if len({f["id"] for f in fragmentos}) != len(fragmentos):
        raise ValueError("Se detectaron identificadores repetidos")
    return fuentes, fragmentos


def cargar_modelo(sin_red: bool = False) -> Any:
    # Importacion tardia: las pruebas de segmentacion no descargan modelos.
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(4)
    modelo = SentenceTransformer(
        MODELO, revision=REVISION, device="cpu", trust_remote_code=False,
        local_files_only=sin_red, model_kwargs={"use_safetensors": True},
    )
    if modelo.get_sentence_embedding_dimension() != DIMENSION:
        raise ValueError("El modelo no tiene las 384 dimensiones esperadas")
    modelo.max_seq_length = 512
    return modelo


def validar_vectores(vectores: Any, cantidad: int) -> np.ndarray:
    matriz = np.asarray(vectores, dtype=np.float32)
    if cantidad <= 0 or matriz.shape != (cantidad, DIMENSION):
        raise ValueError(f"Forma de vectores incorrecta: {matriz.shape}")
    if not np.isfinite(matriz).all():
        raise ValueError("Hay valores no finitos en los vectores")
    if not np.allclose(np.linalg.norm(matriz, axis=1), 1.0, atol=1e-4):
        raise ValueError("Los vectores no estan normalizados")
    return matriz


def generar(sin_red: bool = False) -> None:
    if any(not (ENTRADA / n).is_file() for n in DOCUMENTOS):
        raise FileNotFoundError("Ejecuta primero python src/cerebro_rag/conversion.py")
    print(f"Modelo: {MODELO} | dispositivo: CPU", flush=True)
    print("La primera carga requiere descargar el modelo, salvo que ya este en cache.", flush=True)
    modelo = cargar_modelo(sin_red)
    fuentes, fragmentos = preparar_fragmentos(modelo.tokenizer)
    print(f"Documentos: {len(fuentes)} | secciones: {sum(f['secciones'] for f in fuentes)}")
    print(f"Fragmentos: {len(fragmentos)} | maximo: {MAX_TOKENS} tokens por entrada")
    vectores = modelo.encode(
        ["passage: " + f["texto"] for f in fragmentos],
        batch_size=8, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    matriz = validar_vectores(vectores, len(fragmentos))
    for fragmento, vector in zip(fragmentos, matriz, strict=True):
        fragmento["vector"] = vector.tolist()
    datos = {
        "version": 1, "modelo": MODELO, "revision": REVISION,
        "dimension": DIMENSION, "normalizados": True,
        "max_tokens": MAX_TOKENS, "solapamiento_palabras": SOLAPAMIENTO,
        "fuentes": fuentes, "fragmentos": fragmentos,
    }
    # Un unico resultado persistente; reemplazo atomico para no dejar JSON a medias.
    temporal = SALIDA.with_suffix(".json.tmp")
    try:
        temporal.write_text(json.dumps(datos, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporal.replace(SALIDA)
    finally:
        temporal.unlink(missing_ok=True)
    print(f"Vectores: {matriz.shape[0]} x {matriz.shape[1]}")
    print("Valores finitos y normalizacion: OK")
    print(f"Guardado: {SALIDA.relative_to(RAIZ)}")


def leer_vectores(ruta: Path = SALIDA, carpeta: Path = ENTRADA) -> dict:
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError("No existe vectores.json. Ejecuta embeddings.py sin --consulta")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    if (datos.get("version"), datos.get("modelo"), datos.get("revision"), datos.get("dimension")) != (
        1, MODELO, REVISION, DIMENSION
    ):
        raise ValueError("Los vectores usan otro modelo o formato; vuelve a generarlos")
    if datos.get("max_tokens") != MAX_TOKENS or datos.get("solapamiento_palabras") != SOLAPAMIENTO:
        raise ValueError("Cambio la configuracion de fragmentacion; vuelve a generar los vectores")
    fuentes = datos["fuentes"]
    if len(fuentes) != len(DOCUMENTOS) or {f["markdown"] for f in fuentes} != set(DOCUMENTOS):
        raise ValueError("El archivo de vectores no corresponde a los cinco documentos")
    for fuente in fuentes:
        actual = (Path(carpeta) / fuente["markdown"]).read_text(encoding="utf-8-sig")
        if sha256(actual) != fuente["sha256_md"]:
            raise ValueError("Cambio un Markdown: vuelve a ejecutar embeddings.py")
    fragmentos = datos["fragmentos"]
    validar_vectores([f["vector"] for f in fragmentos], len(fragmentos))
    if len({f["id"] for f in fragmentos}) != len(fragmentos):
        raise ValueError("Hay fragmentos repetidos")
    return datos


def consultar(pregunta: str, sin_red: bool = False) -> None:
    if not pregunta.strip():
        raise ValueError("Escribe una pregunta no vacia")
    datos = leer_vectores()
    modelo = cargar_modelo(sin_red)
    consulta = "query: " + pregunta.strip()
    if contar_tokens(modelo.tokenizer, consulta) > 512:
        raise ValueError("La pregunta excede 512 tokens; acortala")
    vector = modelo.encode([consulta], normalize_embeddings=True, convert_to_numpy=True)
    consulta_vector = validar_vectores(vector, 1)[0]
    fragmentos = datos["fragmentos"]
    matriz = validar_vectores([f["vector"] for f in fragmentos], len(fragmentos))
    puntajes = matriz @ consulta_vector
    print("RECUPERACION LOCAL: no es una respuesta del LLM ni garantiza evidencia suficiente.")
    for lugar, indice in enumerate(np.argsort(-puntajes, kind="stable")[:3], start=1):
        f = fragmentos[int(indice)]
        print(f"\n{lugar}. {f['archivo']} | {f['seccion']} | parte {f['parte']}/{f['total_partes']}")
        print(f"Similitud: {float(puntajes[indice]):.4f} (no es una probabilidad de acierto)")
        print(f["texto"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consulta", help="Recupera tres fragmentos, sin usar un LLM")
    parser.add_argument("--sin-red", action="store_true", help="Carga solo desde la cache del modelo")
    args = parser.parse_args()
    try:
        if args.consulta is None:
            generar(args.sin_red)
        else:
            consultar(args.consulta, args.sin_red)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
