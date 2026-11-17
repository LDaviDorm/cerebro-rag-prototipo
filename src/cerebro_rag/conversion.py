"""Convierte a Markdown el corpus de data/ sin usar servicios externos."""

import csv
import json
from pathlib import Path

import anydoc


RAIZ = Path(__file__).resolve().parents[2]
ENTRADA = RAIZ / "data"
SALIDA = ENTRADA / "converted"
FORMATOS = {".pdf", ".txt", ".md", ".csv", ".json"}


def contenido_markdown(archivo: Path) -> str:
    extension = archivo.suffix.lower()

    if extension in {".txt", ".md"}:
        return archivo.read_text(encoding="utf-8-sig")

    if extension == ".pdf":
        # La conversión ocurre localmente.
        return anydoc.to_markdown(str(archivo))

    if extension == ".csv":
        with archivo.open(encoding="utf-8-sig", newline="") as f:
            lector = csv.DictReader(f)
            if not lector.fieldnames:
                raise ValueError("El CSV no contiene encabezados")
            registros = list(lector)
        if not registros:
            raise ValueError("El CSV no contiene registros")
        partes = [f"# {archivo.stem}"]
        for numero, registro in enumerate(registros, start=1):
            partes.append(f"## Registro {registro.get('id') or numero}")
            for campo, valor in registro.items():
                if campo and valor and valor.strip():
                    partes.append(f"**{campo.replace('_', ' ').capitalize()}:** {valor.strip()}")
        return "\n\n".join(partes)

    if extension == ".json":
        datos = json.loads(archivo.read_text(encoding="utf-8-sig"))
        # Estructura verificada de glosario_comercio.json.
        if not isinstance(datos, dict) or not isinstance(datos.get("terminos"), list):
            raise ValueError("Se esperaba un JSON con una lista 'terminos'")
        fuente = datos.get("fuente", {})
        partes = [f"# {datos.get('titulo', archivo.stem)}"]
        if isinstance(fuente, dict):
            partes.append(f"Fuente: {fuente.get('url', '')}")
            partes.append(f"Artículo: {fuente.get('articulo', '')}")
        for termino in datos["terminos"]:
            partes.append(
                f"## {termino['id']} - {termino['termino']} "
                f"(fracción {termino['fraccion']})"
            )
            partes.append(termino["definicion"])
        return "\n\n".join(partes)

    raise ValueError(f"Formato no admitido: {extension}")


def convertir_archivo(archivo: Path, carpeta_salida: Path = SALIDA) -> Path:
    archivo = Path(archivo)
    if not archivo.is_file():
        raise FileNotFoundError(f"No existe: {archivo}")
    if archivo.suffix.lower() not in FORMATOS:
        raise ValueError(f"Formato no admitido: {archivo.suffix}")

    contenido = contenido_markdown(archivo).strip()
    if not contenido:
        raise ValueError(f"Sin contenido útil: {archivo.name}")

    carpeta_salida.mkdir(parents=True, exist_ok=True)
    destino = carpeta_salida / f"{archivo.stem}_{archivo.suffix[1:].lower()}.md"
    destino.write_text(
        f"**Archivo de origen:** `{archivo.name}`\n\n{contenido}\n",
        encoding="utf-8",
    )
    return destino


def main() -> None:
    archivos = sorted(
        p for p in ENTRADA.iterdir()
        if p.is_file() and p.suffix.lower() in FORMATOS
    )
    if not archivos:
        raise SystemExit("No se encontraron documentos en data/")

    fallas = 0
    for archivo in archivos:
        try:
            destino = convertir_archivo(archivo)
            print(f"OK: {archivo.name} -> {destino.name}")
        except (OSError, ValueError, KeyError, TypeError, anydoc.ConvertError) as error:
            fallas += 1
            print(f"ERROR: {archivo.name}: {error}")
    print(f"Resultado: {len(archivos) - fallas}/{len(archivos)} archivos convertidos")
    if fallas:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
