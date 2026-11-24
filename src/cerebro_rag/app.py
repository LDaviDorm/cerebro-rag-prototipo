"""Interfaz de chat del prototipo Cerebro RAG (Streamlit).

Ejecutar desde la raiz del repositorio:
    streamlit run src/cerebro_rag/app.py
"""
from __future__ import annotations

import io
from pathlib import Path
import re
import sys
import threading

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cerebro_rag import embeddings as e
from cerebro_rag import rag

TITULO = "Cerebro RAG"
SUBTITULO = "Asistente de consulta documental sobre comercio electrónico y protección al consumidor en México"
CARPETA_LOGO = e.RAIZ / "assets"
EXTENSIONES_LOGO = ("png", "jpg", "jpeg", "webp")
MAX_BYTES_LOGO = 2 * 1024 * 1024
MAX_NOMBRE = 40


# ---------------------------------------------------------------- utilidades
def limpiar_nombre(texto: str | None) -> str:
    """Nombre en una sola linea, sin caracteres de control y de longitud acotada."""
    if not texto:
        return ""
    texto = re.sub(r"[\x00-\x1f\x7f]", " ", texto)
    return " ".join(texto.split())[:MAX_NOMBRE].strip()


def escapar_markdown(texto: str) -> str:
    """Evita que nombres o textos se interpreten como Markdown, HTML o LaTeX."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~<>$&])", r"\\\1", texto)


def personalizar(respuesta: str, nombre: str) -> str:
    """Antepone el nombre al texto; el nombre NO se envia al modelo."""
    nombre = limpiar_nombre(nombre)
    if not nombre:
        return respuesta
    return f"**{escapar_markdown(nombre)}**, esto es lo que encontré en los documentos:\n\n{respuesta}"


def saludo_inicial(nombre: str) -> str:
    nombre = limpiar_nombre(nombre)
    if nombre:
        return (f"Hola, **{escapar_markdown(nombre)}**. Pregúntame sobre los documentos cargados "
                "y responderé con las fuentes de donde sale la información.")
    return ("Hola. Pregúntame sobre los documentos cargados. "
            "Si escribes tu nombre en el panel de la izquierda, me dirigiré a ti por tu nombre.")


def buscar_logo(carpeta: Path = CARPETA_LOGO) -> Path | None:
    for extension in EXTENSIONES_LOGO:
        ruta = carpeta / f"logo.{extension}"
        if ruta.is_file():
            return ruta
    return None


def guardar_logo(contenido: bytes, nombre_archivo: str, carpeta: Path = CARPETA_LOGO) -> Path:
    """Valida que sea una imagen real y la guarda como assets/logo.<extension>."""
    from PIL import Image

    extension = Path(nombre_archivo).suffix.lower().lstrip(".")
    if extension not in EXTENSIONES_LOGO:
        raise ValueError("Usa un logo PNG, JPG o WEBP")
    if len(contenido) > MAX_BYTES_LOGO:
        raise ValueError("El logo no debe superar 2 MB")
    try:
        Image.open(io.BytesIO(contenido)).verify()
    except Exception:
        raise ValueError("El archivo no es una imagen valida") from None
    quitar_logo(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / f"logo.{extension}"
    destino.write_bytes(contenido)
    return destino


def quitar_logo(carpeta: Path = CARPETA_LOGO) -> None:
    for extension in EXTENSIONES_LOGO:
        (carpeta / f"logo.{extension}").unlink(missing_ok=True)


# ----------------------------------------------------------------- interfaz
def _recursos():
    import streamlit as st

    @st.cache_resource(show_spinner="Cargando el modelo de búsqueda (solo la primera vez)...")
    def preparar():
        # E5 se carga una sola vez y se reutiliza en todas las preguntas.
        modelo = e.cargar_modelo(sin_red=True)
        e.cargar_modelo = lambda sin_red=False: modelo
        return threading.Lock()

    return preparar()


def _cliente(proveedor: str):
    import streamlit as st

    @st.cache_resource
    def crear(nombre: str):
        return rag.crear_cliente(nombre)

    return crear(proveedor)


def _responder(pregunta: str, nombre: str, proveedor: str) -> dict:
    """Recupera, genera y devuelve un mensaje listo para mostrar. No lanza excepciones."""
    try:
        try:
            bloqueo = _recursos()
        except OSError:
            raise rag.ErrorRAG("No se pudo cargar el modelo E5. Ejecuta primero "
                               "python src/cerebro_rag/embeddings.py con Internet") from None
        with bloqueo:
            fuentes = rag.recuperar(pregunta)
        resultado = rag.generar_respuesta(pregunta, fuentes, _cliente(proveedor), proveedor)
        return {
            "role": "assistant", "error": False,
            "content": personalizar(resultado["respuesta"], nombre),
            "fuentes": resultado["fuentes"], "tokens": resultado["tokens"],
            "modelo": resultado["modelo"],
        }
    except Exception as error:
        return {"role": "assistant", "error": True, "fuentes": [], "tokens": None,
                "content": rag.mensaje_error(error, proveedor)}


def _mostrar_mensaje(mensaje: dict) -> None:
    import streamlit as st

    if mensaje.get("error"):
        st.error(mensaje["content"])
        return
    st.markdown(mensaje["content"])
    if mensaje.get("fuentes"):
        with st.expander(f"Fuentes citadas ({len(mensaje['fuentes'])})"):
            for fuente in mensaje["fuentes"]:
                st.markdown(f"**[{fuente['fuente']}] {escapar_markdown(fuente['archivo'])}** · "
                            f"{escapar_markdown(fuente['seccion'])}")
                for evidencia in fuente["evidencias"]:
                    st.markdown("> " + escapar_markdown(evidencia))
    if mensaje.get("tokens"):
        t = mensaje["tokens"]
        st.caption(f"{mensaje.get('modelo')} · tokens: entrada {t['entrada']}, salida {t['salida']}")


def _panel_lateral(proveedor_error: str | None) -> None:
    import streamlit as st

    with st.sidebar:
        st.header("Tu perfil")
        st.text_input("Tu nombre", key="nombre_ingresado", max_chars=MAX_NOMBRE,
                      placeholder="Escribe tu nombre")

        st.header("Logo de la empresa")
        subido = st.file_uploader("Sube un logo (PNG, JPG o WEBP, máx. 2 MB)",
                                  type=list(EXTENSIONES_LOGO), key="logo_subido")
        if subido is not None and st.session_state.get("logo_procesado") != subido.file_id:
            st.session_state["logo_procesado"] = subido.file_id
            try:
                guardar_logo(subido.getvalue(), subido.name)
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        if buscar_logo() is not None and st.button("Quitar logo"):
            quitar_logo()
            st.session_state["logo_procesado"] = None
            st.rerun()
        st.caption("También puedes copiar el archivo a assets/logo.png.")

        st.divider()
        if proveedor_error:
            st.warning(proveedor_error)
        else:
            st.caption(f"Generación: {rag.NOMBRES_PROVEEDOR[st.session_state['proveedor']]}")
        if st.button("Limpiar conversación"):
            st.session_state["mensajes"] = []
            st.rerun()


def main() -> None:
    import streamlit as st

    logo = buscar_logo()
    st.set_page_config(page_title=TITULO, page_icon=str(logo) if logo else "💬", layout="centered")
    if logo:
        st.logo(str(logo), size="large")

    st.session_state.setdefault("mensajes", [])
    proveedor_error = None
    try:
        st.session_state["proveedor"] = rag.proveedor_predeterminado()
    except Exception as error:
        st.session_state["proveedor"] = "openai"
        proveedor_error = rag.mensaje_error(error)
    _panel_lateral(proveedor_error)

    nombre = limpiar_nombre(st.session_state.get("nombre_ingresado"))
    st.title(TITULO)
    st.caption(SUBTITULO)

    with st.chat_message("assistant"):
        st.markdown(saludo_inicial(nombre))
    for mensaje in st.session_state["mensajes"]:
        with st.chat_message(mensaje["role"]):
            _mostrar_mensaje(mensaje)

    pregunta = st.chat_input("Escribe tu pregunta sobre los documentos")
    if not pregunta:
        return
    st.session_state["mensajes"].append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.text(pregunta)
    with st.chat_message("assistant"):
        with st.spinner("Buscando en los documentos y generando la respuesta..."):
            respuesta = _responder(pregunta, nombre, st.session_state["proveedor"])
        _mostrar_mensaje(respuesta)
    st.session_state["mensajes"].append(respuesta)


if __name__ == "__main__":
    main()
