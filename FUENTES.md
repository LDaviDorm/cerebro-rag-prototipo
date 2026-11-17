# Material de trabajo: Cerebro RAG

## Caso de uso y límites

Asistente académico de **consulta documental sobre comercio electrónico y protección al consumidor en México**. Debe responder a partir de los cinco archivos de `data/`, mostrar el documento y artículo o registro que respalda su respuesta, y reconocer preguntas sin evidencia suficiente.

## Qué se incluye

| Archivo de entrada | Contenido comprobable | Naturaleza |
|---|---|---|
| `data/lfpc_extracto.pdf` | 5 páginas; 13 artículos: 32, 33, 34, 76 BIS, 76 BIS 1 y 77 a 84 | Extracto de la LFPC recompuesto en PDF con texto seleccionable. No es el PDF original. |
| `data/codigo_etica_extracto.txt` | 15 artículos: 1, 2, 4, 5 y 7 a 17 | Transcripción normalizada de la publicación del Código de Ética. |
| `data/requisitos_tienda.csv` | 14 registros; incisos a–n del artículo 6 del Código | Tabla derivada. No es un CSV publicado originalmente por PROFECO. |
| `data/glosario_comercio.json` | 10 definiciones; fracciones I–X del artículo 3 del Código | JSON derivado. |
| `data/distintivo_digital_extracto.md` | 15 artículos: 9 a 17 y 21 a 26 | Extracto de los lineamientos; artículo 15 identificado con la redacción de 2022. |


## Fuentes oficiales

**F1. Ley Federal de Protección al Consumidor — Cámara de Diputados.** El PDF consultado indica última reforma DOF 12-12-2025.

https://www.diputados.gob.mx/LeyesBiblio/pdf/LFPC.pdf

**F2. Acuerdo por el que se emite el Código de Ética en materia de Comercio Electrónico — PROFECO / DOF, 26-02-2021.** 

https://sidof.segob.gob.mx/notas/docFuente/5612351

**F3. Lineamientos para la solicitud, uso y registro del Distintivo Digital Profeco — PROFECO / DOF, 26-02-2021.** Se seleccionan los artículos 9–14, 16–17 y 21–26.

https://sidof.segob.gob.mx/notas/docFuente/5612350

**F4. Acuerdo de modificación de los lineamientos — PROFECO / DOF, 10-06-2022.** Aporta únicamente la redacción del artículo 15 empleada en el Markdown. No se reproduce también la redacción de 2021 ni se consolida silenciosamente el resto de los lineamientos.

https://sidof.segob.gob.mx/notas/docFuente/5654764

Estas fechas identifican las versiones utilizadas. El conjunto queda congelado para reproducir la demostración; no se presenta como un servicio de legislación actualizada. Hay referencias a artículos o normas no incluidos y el sistema debe reconocer esas ausencias.

## Preparación y condiciones de reutilización

Los textos se recuperaron de las fuentes oficiales consultadas, se transcribieron y se normalizaron los espacios y saltos de línea. No se añadieron reglas ni empresas ficticias.

En el PDF se cambian la composición y paginación y se omiten encabezados repetidos y notas históricas intercaladas; se conserva el cuerpo de los 13 artículos seleccionados. Cada artículo identifica la página del PDF oficial. Los títulos de sección y avisos editoriales se distinguen del cuerpo normativo.

En CSV se conservan los incisos y el texto del artículo 6. Las columnas `id` y `ambito` son ayudas editoriales; `ambito` refleja el artículo 2 sobre la adhesión voluntaria. En JSON se conservan las diez definiciones del artículo 3, con claves e identificadores editoriales.

https://www.diputados.gob.mx/LeyesBiblio/pdf/LFDA.pdf

## Validación realizada

Se verificó lectura de los cinco archivos: PDF con texto seleccionable, CSV con 14 registros y columnas consistentes, JSON con 10 identificadores únicos y archivos textuales UTF-8 sin caracteres de sustitución.


## Evaluación y uso en la aplicación

`evaluacion.csv` contiene **20 preguntas de comprobación**: 15 sobre un archivo (tres por formato), 2 que exigen combinar fuentes y 3 sin evidencia suficiente. Incluye criterios de respuesta y localizadores, no resultados de ejecución.

Para aceptar el prototipo, comprobar que cada formato se procesa, que las respuestas recuperan evidencia pertinente, que las citas respaldan lo afirmado y que las tres preguntas sin evidencia no producen datos inventados. 

Este conjunto es intencionadamente pequeño: sirve para validar funcionalidad y trazabilidad. Las pruebas de estrés medirán concurrencia y latencia con este volumen.