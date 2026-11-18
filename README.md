# Cerebro RAG — Prototipo académico

Prototipo funcional de **generación aumentada por recuperación (RAG)** para la materia **Administración de Proyectos**.

El caso de demostración es un asistente de consulta documental sobre **comercio electrónico y protección al consumidor en México**. Recupera información de cinco archivos y utiliza un modelo de lenguaje para redactar respuestas con referencias y evidencias tomadas de esos documentos.

> El prototipo responde según las versiones cargadas. No ofrece asesoría jurídica, no certifica vigencia normativa ni representa todavía la infraestructura productiva del centro de datos. La generación mediante OpenAI es una adaptación académica: parte del procesamiento ocurre fuera del equipo.

## 1. Objetivo y entregables

Convertir documentos a un formato común, dividirlos en fragmentos, generar representaciones numéricas —embeddings—, almacenarlas en una base vectorial y recuperar evidencia para responder preguntas.

| Entregable o componente | Estado | Evidencia disponible |
|---|---|---|
| **1.1. Convertidor a Markdown** | Implementado y probado con el corpus actual | Cinco archivos convertidos; pruebas de conversión. |
| **1.2. Convertidor de vectores** | Implementado y probado | 67 secciones, 69 fragmentos y vectores de 384 dimensiones. |
| **1.3. Base de datos vectorial** | Implementada y probada | ChromaDB persistente, verificación de integridad y carga repetida sin duplicados. |
| **Integración RAG con OpenAI** | Funcional; evaluación parcial | Consultas con fuentes, comparación de documentos y un caso sin evidencia comprobados. |
| **2.1. Documentación del prototipo** | En progreso | Falta consolidar el informe final. |
| **2.2. Pruebas de estrés** | Pendiente | Aún no se han medido concurrencia, capacidad ni rendimiento bajo carga. |


## 2. Cómo funciona

```text
PREPARACIÓN LOCAL
PDF / TXT / MD / CSV / JSON
            ↓
       conversion.py
            ↓
     Cinco archivos Markdown
            ↓
       embeddings.py
   Fragmentación + modelo E5 en CPU
            ↓
       vectores.json
            ↓
      vector_store.py
            ↓
    ChromaDB local persistente

CONSULTA
Pregunta → embedding E5 local → búsqueda en Chroma → seis fragmentos
                                                       ↓
                                  rag.py → OpenAI Responses
                                                       ↓
                                     Respuesta + fuentes + evidencias
```

No se entrena un modelo desde cero. E5 representa textos para buscar similitudes; OpenAI redacta la respuesta. Son funciones diferentes.

## 3. Material de trabajo

| Archivo de entrada | Contenido del extracto | Formato |
|---|---|---|
| `data/lfpc_extracto.pdf` | 13 artículos seleccionados de la Ley Federal de Protección al Consumidor. | PDF con texto seleccionable |
| `data/codigo_etica_extracto.txt` | 15 artículos del Código de Ética en materia de Comercio Electrónico. | TXT |
| `data/distintivo_digital_extracto.md` | 15 artículos seleccionados sobre el Distintivo Digital Profeco. | Markdown |
| `data/requisitos_tienda.csv` | 14 registros: incisos del artículo 6 del Código de Ética. | CSV |
| `data/glosario_comercio.json` | 10 definiciones del artículo 3 del Código de Ética. | JSON |

Son **extractos y representaciones preparadas para el proyecto**, no cinco descargas oficiales independientes. El PDF está recompuesto y los archivos CSV y JSON son derivados.

`FUENTES.md` describe la preparación inicial del material; sus observaciones sobre validación corresponden a esa etapa.

## 4. Estructura del repositorio

```text
cerebro-rag-prototipo/
├── data/
│   ├── codigo_etica_extracto.txt
│   ├── distintivo_digital_extracto.md
│   ├── glosario_comercio.json
│   ├── lfpc_extracto.pdf
│   ├── requisitos_tienda.csv
│   └── converted/                 # Generado localmente; no se sube
│       ├── ...cinco archivos .md
│       ├── vectores.json
│       └── chroma/
├── src/
│   └── cerebro_rag/
│       ├── __init__.py
│       ├── conversion.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── rag.py
│       └── evaluacion.py
├── tests/
│   ├── test_conversion.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   └── test_rag.py
├── .env                            # Local y opcional para el modo sin API
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── FUENTES.md
├── evaluacion.csv
└── resultados_recuperacion.csv      # Se genera al ejecutar evaluacion.py
```

La carpeta `converted/`, el entorno Conda y la caché del modelo **no se descargan al clonar el repositorio**. Cada integrante los prepara en su computadora. Las carpetas `__pycache__/` y `.pytest_cache/` son auxiliares.

## 5. Qué hace cada archivo de código

| Módulo | Responsabilidad | Entrada y salida |
|---|---|---|
| [`conversion.py`](src/cerebro_rag/conversion.py) | Lee TXT y MD; convierte el PDF con AnyDoc; organiza los registros CSV y las definiciones JSON como secciones. Conserva el nombre de origen. | `data/` → cinco Markdown en `data/converted/`. |
| [`embeddings.py`](src/cerebro_rag/embeddings.py) | Reconoce artículos y registros, divide secciones largas, conserva referencias y calcula embeddings E5 normalizados en CPU. También permite una búsqueda directa sin Chroma. | Cinco Markdown → `vectores.json`. |
| [`vector_store.py`](src/cerebro_rag/vector_store.py) | Guarda textos, vectores y metadatos en Chroma. Sincroniza por identificadores, elimina registros obsoletos de esta colección y verifica la integridad. | `vectores.json` → `data/converted/chroma/`; consultas y verificación. |
| [`rag.py`](src/cerebro_rag/rag.py) | Recupera seis fragmentos, consulta OpenAI y valida la estructura de la respuesta. El modelo elige evidencias por identificador y Python reconstruye las citas desde el texto local. | Pregunta + base existente → respuesta y fuentes en terminal. No escribe respuestas en archivos. |
| [`evaluacion.py`](src/cerebro_rag/evaluacion.py) | Evalúa recuperación **Top-3** de las 20 preguntas. No consulta OpenAI ni juzga la calidad de sus respuestas. | `evaluacion.csv` + base existente → `resultados_recuperacion.csv`. |
| `__init__.py` | Identifica el paquete de Python. | No se ejecuta como una etapa independiente. |

Las pruebas en `tests/` comprueban los módulos correspondientes. `test_rag.py` usa un cliente y respuestas simulados: **no realiza llamadas reales a OpenAI**.

### Configuración actual

| Parámetro | Valor |
|---|---|
| Modelo de embeddings | `intfloat/multilingual-e5-small` |
| Ejecución de embeddings | CPU; revisión del modelo fijada en `embeddings.py` |
| Dimensión | 384 números por vector |
| Máximo por fragmento | 384 tokens, incluyendo cabecera, prefijo y tokens especiales |
| Solapamiento | Hasta 25 palabras entre partes de una misma sección |
| Colección Chroma | `cerebro_rag_v1` |
| Distancia | Coseno |
| Contexto de `rag.py` | Hasta seis fragmentos, Top-6 |
| Modelo generativo configurado y probado | `gpt-6-luna` |
| Generación | Una solicitud por pregunta, sin reintentos automáticos; máximo de 1,400 tokens de salida |

La similitud de búsqueda **no es un porcentaje de certeza**. La presencia de una cita literal tampoco garantiza que respalde toda la afirmación: hace falta evaluar su contenido.

## 6. Instalación en una computadora nueva

### 6.1. Preparación

Esta guía está orientada al entorno utilizado: **Windows de 64 bits, Anaconda/Conda, VS Code y GitHub Desktop**. Se trabaja con Python 3.12 y embeddings en CPU; no se requiere una GPU dedicada para esta configuración.

Todos los comandos siguientes se ejecutan desde la **raíz del repositorio**, donde está `requirements.txt`, no desde `src/` ni `data/`.

La instalación de paquetes y la primera descarga de E5 requieren Internet. La generación con OpenAI también requiere conexión; el modo local no necesita una clave API.

### 6.2. Crear y activar el entorno Conda

```powershell
conda env list
```

Si aún no existe `cerebro-rag`:

```powershell
conda create -n cerebro-rag python=3.12 pip -y
```

Actívalo:

```powershell
conda activate cerebro-rag
python --version
python -c "import sys; print(sys.executable)"
```

Debe aparecer Python 3.12 y el ejecutable del entorno, normalmente con `envs\cerebro-rag\python.exe` en su ruta.

En VS Code, selecciona **Ctrl + Shift + P → Python: Select Interpreter → cerebro-rag**. El botón de ejecución y la terminal deben utilizar ese mismo intérprete.

### 6.3. Instalar las dependencias

Instala primero PyTorch para CPU y después los requerimientos:

```powershell
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

El último comando debe terminar con `No broken requirements found.`.

Estas son las versiones fijadas para el desarrollo documentado. **Se instalan mediante `requirements.txt`; no es necesario ejecutar una instalación por cada fila.**

| Paquete | Versión fijada | Uso |
|---|---|---|
| `firecrawl-anydoc` | `0.2.4` | Conversión local del PDF; se importa como `anydoc`. |
| `pytest` | `8.4.2` | Pruebas automatizadas. |
| `torch` | `2.10.0` | Ejecución del modelo de embeddings en CPU. |
| `sentence-transformers` | `5.1.2` | Carga y uso de E5. |
| `transformers` | `4.57.1` | Soporte del modelo y del tokenizador. |
| `numpy` | `2.3.5` | Operaciones y validación de vectores. |
| `chromadb` | `1.5.9` | Base vectorial local. |
| `openai` | `3.52.0` | Cliente de la API de generación. |
| `python-dotenv` | `1.2.4` | Lectura de la configuración local `.env`. |

`csv`, `json` y `pathlib` forman parte de Python y no se instalan aparte. Las versiones fijadas no significan que sean las más recientes y no congelan todas las dependencias transitivas.

## 7. Preparar los documentos y la base local

En una instalación nueva, ejecuta estos comandos **en orden**, comprobando que cada uno termine correctamente:

### 7.1. Convertir los documentos

```powershell
python src/cerebro_rag/conversion.py
```

Resultado registrado: `Resultado: 5/5 archivos convertidos`.

### 7.2. Generar embeddings

```powershell
python src/cerebro_rag/embeddings.py
```

La primera ejecución descarga el modelo E5 y lo conserva en la caché local. Resultado registrado con este corpus: **5 documentos, 67 secciones, 69 fragmentos y una matriz de 69 × 384**. Se genera `data/converted/vectores.json`.

### 7.3. Crear o sincronizar Chroma

```powershell
python src/cerebro_rag/vector_store.py
python src/cerebro_rag/vector_store.py --verificar
```

Resultado registrado: **69 registros de 384 dimensiones** y verificación de identificadores, textos, referencias y vectores correcta. Repetir la carga no debe duplicar los registros.

Las cargas deben ejecutarse en serie. No cargues y modifiques la colección simultáneamente desde varios procesos.

### 7.4. Ejecutar todas las pruebas

```powershell
python -m pytest -q
```

Último resultado reportado en el equipo de desarrollo:

```text
105 passed, 10 warnings in 5.36s
```

En otra computadora el tiempo puede cambiar.

## 8. Consultas de demostración

### 8.1. Recuperación local, sin OpenAI

```powershell
python src/cerebro_rag/rag.py --pregunta "¿Cuál es la vigencia del Distintivo Digital Profeco?" --solo-contexto
```

Muestra seis fragmentos y sus referencias. No lee `.env` ni llama a OpenAI. Requiere E5 ya descargado y la base preparada. En esta consulta se comprobó la recuperación del artículo 9.

Para comprobar por separado la búsqueda de Chroma, que devuelve tres resultados por defecto:

```powershell
python src/cerebro_rag/vector_store.py --consulta "¿Qué información debe contener una póliza de garantía?" --sin-red
```

En la prueba registrada, el artículo 78 apareció en primer lugar. `--sin-red` exige que E5 esté en la caché; no descarga el modelo.

### 8.2. Configurar OpenAI, solo para generar respuestas

El acceso al repositorio de GitHub no concede acceso al proyecto de OpenAI ni a sus créditos.


Crea un archivo llamado exactamente `.env` en la raíz del repositorio:

```dotenv
OPENAI_API_KEY=TU_CLAVE_REAL
```

Sustituye el marcador únicamente en tu computadora. `.env` es un archivo de configuración, **no otro entorno Conda**.

Comprueba que esté excluido de Git:

```powershell
git check-ignore -v .env
git ls-files -- .env
```

El primer comando debe mostrar una regla de exclusión y el segundo no debe imprimir nada. Verifica la lectura sin mostrar la clave:

```powershell
python -c "from dotenv import load_dotenv; import os; load_dotenv('.env'); print('Clave detectada:', bool(os.getenv('OPENAI_API_KEY')))"
```

`True` confirma que existe un valor, **no que la clave sea válida ni tenga saldo**. Si ya existe una variable de entorno `OPENAI_API_KEY`, el código la conserva y tiene prioridad sobre `.env`.

### 8.3. Generar una respuesta con fuentes

Estas consultas **sí envían la pregunta y el contexto seleccionado a OpenAI y consumen uso de API**:

```powershell
python src/cerebro_rag/rag.py --pregunta "¿Qué información debe contener una póliza de garantía?"
```

Ejemplo de comparación entre documentos ya probado:

```powershell
python src/cerebro_rag/rag.py --pregunta "Compara la información de garantías del artículo 6, inciso e, del Código de Ética con lo que exige el artículo 78 de la LFPC para la póliza."
```

La salida muestra la respuesta, referencias como `[S1]`, las evidencias reconstruidas desde la base local y el uso de tokens informado por OpenAI. Las etiquetas corresponden a esa consulta, no a identificadores permanentes de un artículo.

Caso de comprobación de falta de evidencia:

```powershell
python src/cerebro_rag/rag.py --pregunta "¿Cuántas laptops tiene disponibles hoy la tienda Ejemplo del Centro?"
```

El comportamiento esperado es reconocer que los fragmentos no contienen la respuesta, sin inventar existencias. Debe comprobarse en cada evaluación; no es una garantía para toda pregunta futura.

**El código actual de `rag.py` no guarda las respuestas ni los tiempos en un informe automático.** La evaluación completa de generación sigue pendiente.

## 9. Evaluación y resultados registrados

### 9.1. Evaluador local

```powershell
python src/cerebro_rag/evaluacion.py
```

Lee las 20 preguntas de `evaluacion.csv` y genera `resultados_recuperacion.csv` en la raíz. No modifica la base ni llama a OpenAI. La distribución es: 15 preguntas de una referencia, 2 de varias referencias y 3 sin evidencia suficiente.

> **Diferencia importante:** `evaluacion.py` sigue midiendo **Top-3**, mientras `rag.py` usa **Top-6**. Ejecutar el evaluador no produce automáticamente métricas Top-6. Las referencias esperadas están definidas en el evaluador y corresponden exclusivamente al conjunto v1.

### 9.2. Métricas de recuperación

Resultados observados durante el desarrollo:

| Comprobación | Resultado | Interpretación |
|---|---|---|
| Cobertura completa Top-3 | 15/17 — 88.2 % | Todas las referencias esperadas dentro de tres resultados. |
| Primera referencia correcta | 13/15 — 86.7 % | Solo preguntas con una referencia esperada. |
| Cobertura completa Top-5 | 16/17 — 94.1 % | Medida en una comparación adicional desde terminal. |
| Cobertura completa Top-10 | 17/17 — 100 % | Medida en esa misma comparación. |
| Top-6 seleccionado para el RAG | 17/17 inferido de las posiciones observadas | Las referencias faltantes estaban en posiciones 4 y 6; se comprobaron después los dos casos en el modo de contexto. No sustituye una evaluación completa nueva. |

Las tres preguntas sin evidencia no se puntúan como aciertos de recuperación: requieren evaluar la respuesta y su abstención. Top-6 se eligió usando las mismas preguntas, por lo que este es un conjunto de desarrollo, no una evaluación independiente.

## 10. Seguridad y archivos locales

Mantén estas reglas en `.gitignore`, sin duplicarlas si ya existen:

```gitignore
.env
.env.*
!.env.example
.venv/
env/
__pycache__/
*.py[cod]
.pytest_cache/
.vscode/
data/converted/
```