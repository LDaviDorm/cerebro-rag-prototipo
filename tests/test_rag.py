"""Pruebas SIN API ni descarga de modelos.
"""
import copy
import json
from pathlib import Path
import socket
import sys
from types import ModuleType, SimpleNamespace

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from cerebro_rag import rag


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("Las pruebas RAG no deben abrir conexiones de red")
    monkeypatch.setattr(socket.socket, "connect", prohibido)
    monkeypatch.setattr(socket.socket, "connect_ex", prohibido)
    monkeypatch.setattr(socket, "create_connection", prohibido)


@pytest.fixture
def resultados():
    # Material sintetico: no pretende reproducir la LFPC real.
    return [{
        "id": "fragmento-prueba-1", "similitud": 0.89,
        "texto": "ARTÍCULO 78\n\nLa póliza de prueba describe su duración y sus condiciones.\nSe entrega con el producto de prueba.",
        "metadatos": {
            "archivo": "lfpc_extracto.pdf", "seccion": "ARTÍCULO 78",
            "parte": 1, "total_partes": 1,
            "notas_documento": "Documento sintetico para pruebas, no norma vigente.",
        },
    }]


@pytest.fixture
def fuentes(resultados):
    return rag.preparar_fuentes(resultados)


@pytest.fixture
def respuesta_valida():
    return {
        "evidencia_suficiente": True,
        "afirmaciones": [{
            "texto": "Según el texto de prueba, la póliza describe su duración y condiciones.",
            "citas": [{"evidencia_id": "S1-E1"}],
        }],
    }


class ClienteSimulado:
    def __init__(self, datos=None, *, status="completed", bruto=None, refusal=False):
        contenido = [SimpleNamespace(type="refusal")] if refusal else []
        self.salida = SimpleNamespace(
            status=status, output=[SimpleNamespace(content=contenido)],
            output_text=json.dumps(datos, ensure_ascii=False) if bruto is None else bruto,
            usage=SimpleNamespace(input_tokens=100, output_tokens=50),
        )
        self.llamadas = []
        self.responses = SimpleNamespace(create=self.create)
        self.cerrado = False

    def create(self, **kwargs):
        self.llamadas.append(kwargs)
        return self.salida

    def close(self):
        self.cerrado = True


def test_prepara_referencias_desde_chroma_sin_puntajes(resultados):
    original = copy.deepcopy(resultados)
    fuentes = rag.preparar_fuentes(resultados)
    assert fuentes[0]["fuente"] == "S1"
    assert fuentes[0]["archivo"] == "lfpc_extracto.pdf"
    assert fuentes[0]["seccion"] == "ARTÍCULO 78"
    assert fuentes[0]["notas_documento"] == resultados[0]["metadatos"]["notas_documento"]
    assert "similitud" not in fuentes[0]
    assert resultados == original


@pytest.mark.parametrize("caso", ["archivo_ajeno", "vacio", "duplicado", "demasiados"])
def test_rechaza_contexto_incorrecto(resultados, caso):
    if caso == "archivo_ajeno":
        resultados[0]["metadatos"]["archivo"] = "evaluacion.csv"
    elif caso == "vacio":
        resultados[0]["texto"] = " "
    elif caso == "duplicado":
        resultados += copy.deepcopy(resultados)
    else:
        ejemplo = copy.deepcopy(resultados[0])
        resultados[:] = []
        for i in range(7):
            registro = copy.deepcopy(ejemplo)
            registro["id"] = f"fragmento-prueba-{i}"
            resultados.append(registro)
    with pytest.raises(ValueError):
        rag.preparar_fuentes(resultados)


@pytest.mark.parametrize("pregunta", ["", "  ", None, "x" * 2001])
def test_rechaza_preguntas_invalidas(pregunta):
    with pytest.raises(ValueError):
        rag.validar_pregunta(pregunta)


def test_fuentes_del_esquema_solo_permiten_ids_recuperados(fuentes):
    formato = rag.formato_respuesta(fuentes)
    assert formato["strict"] is True
    esquema = formato["schema"]
    assert esquema["additionalProperties"] is False
    cita = esquema["properties"]["afirmaciones"]["items"]["properties"]["citas"]["items"]
    assert cita["properties"]["evidencia_id"]["enum"] == ["S1-E1"]


def test_respuesta_con_citas_validas(fuentes, respuesta_valida):
    resultado = rag.validar_respuesta(respuesta_valida, fuentes)
    assert resultado["evidencia_suficiente"] is True
    assert resultado["respuesta"].endswith("[S1]")
    assert resultado["fuentes"][0]["id_fragmento"] == "fragmento-prueba-1"
    assert resultado["fuentes"][0]["archivo"] == "lfpc_extracto.pdf"


def test_cita_se_extrae_del_texto_local_sin_copiarla(fuentes, respuesta_valida):
    fuentes[0]["texto"] = fuentes[0]["texto"].replace("su duración", "su\n   duración")
    resultado = rag.validar_respuesta(respuesta_valida, fuentes)
    assert "La póliza de prueba describe su duración" in resultado["fuentes"][0]["evidencias"][0]
    assert resultado["evidencia_suficiente"]


@pytest.mark.parametrize("caso", [
    "raiz", "tipo_booleano", "campo_extra", "sin_afirmaciones", "sin_texto",
    "sin_citas", "id_inventado", "cita_inventada", "cita_malformada", "cita_repetida",
    "referencia_en_texto", "nota_no_es_evidencia", "sin_evidencia_con_afirmaciones",
])
def test_bloquea_salida_invalida(fuentes, respuesta_valida, caso):
    datos = respuesta_valida
    afirmacion = datos["afirmaciones"][0]
    cita = afirmacion["citas"][0]
    if caso == "raiz":
        datos = []
    elif caso == "tipo_booleano":
        datos["evidencia_suficiente"] = "true"
    elif caso == "campo_extra":
        datos["explicacion"] = "extra"
    elif caso == "sin_afirmaciones":
        datos["afirmaciones"] = []
    elif caso == "sin_texto":
        afirmacion["texto"] = " "
    elif caso == "sin_citas":
        afirmacion["citas"] = []
    elif caso == "id_inventado":
        cita["evidencia_id"] = "S99-E1"
    elif caso == "cita_inventada":
        cita["evidencia_id"] = "S1-E999"
    elif caso == "cita_malformada":
        cita["texto_inventado"] = "No se debe aceptar este campo"
    elif caso == "cita_repetida":
        afirmacion["citas"] *= 2
    elif caso == "referencia_en_texto":
        afirmacion["texto"] += " [S99]"
    elif caso == "nota_no_es_evidencia":
        cita["evidencia_id"] = fuentes[0]["notas_documento"]
    elif caso == "sin_evidencia_con_afirmaciones":
        datos["evidencia_suficiente"] = False
    with pytest.raises(rag.ErrorRAG):
        rag.validar_respuesta(datos, fuentes)


def test_sin_evidencia_no_muestra_fuentes_no_utilizadas(fuentes):
    resultado = rag.validar_respuesta({"evidencia_suficiente": False, "afirmaciones": []}, fuentes)
    assert resultado["respuesta"] == rag.SIN_EVIDENCIA
    assert resultado["fuentes"] == []


def test_varias_fuentes_y_afirmaciones(resultados, respuesta_valida):
    segunda = copy.deepcopy(resultados[0])
    segunda["id"] = "fragmento-prueba-2"
    segunda["metadatos"]["seccion"] = "ARTÍCULO 79"
    fuentes = rag.preparar_fuentes(resultados + [segunda])
    cita2 = {"evidencia_id": "S2-E1"}
    respuesta_valida["afirmaciones"][0]["citas"].append(cita2)
    respuesta_valida["afirmaciones"] *= 2
    r = rag.validar_respuesta(respuesta_valida, fuentes)
    assert len(r["fuentes"]) == 2
    assert r["respuesta"].count("[S1] [S2]") == 2
    assert len(r["fuentes"][0]["evidencias"]) == 1


def test_solicitud_usa_responses_con_limites_y_sin_herramientas(fuentes, respuesta_valida):
    cliente = ClienteSimulado(respuesta_valida)
    r = rag.generar_respuesta("  Pregunta de prueba  ", fuentes, cliente)
    assert len(cliente.llamadas) == 1
    solicitud = cliente.llamadas[0]
    assert solicitud["model"] == "gpt-6-luna"
    assert solicitud["store"] is False
    assert solicitud["max_output_tokens"] == rag.MAX_SALIDA
    assert solicitud["reasoning"] == {"effort": "none"}
    assert "tools" not in solicitud
    assert "previous_response_id" not in solicitud
    entrada = json.loads(solicitud["input"])
    assert entrada["pregunta"] == "Pregunta de prueba"
    assert entrada["fuentes"][0]["archivo"] == fuentes[0]["archivo"]
    assert entrada["fuentes"][0]["evidencias"][0]["id"] == "S1-E1"
    assert "notas_documento" not in entrada["fuentes"][0]
    assert "texto" not in entrada["fuentes"][0]
    assert r["tokens"] == {"entrada": 100, "salida": 50}


def test_sin_fragmentos_no_llama_a_openai():
    cliente = ClienteSimulado()
    r = rag.generar_respuesta("Pregunta", [], cliente)
    assert not cliente.llamadas
    assert r["modelo"] is None
    assert r["tokens"] is None


@pytest.mark.parametrize("caso", ["incompleta", "rechazo", "texto_vacio", "json_roto"])
def test_bloquea_respuestas_no_completas(fuentes, respuesta_valida, caso):
    cliente = ClienteSimulado(respuesta_valida)
    if caso == "incompleta":
        cliente.salida.status = "incomplete"
    elif caso == "rechazo":
        cliente.salida.output[0].content = [SimpleNamespace(type="refusal")]
    elif caso == "texto_vacio":
        cliente.salida.output_text = ""
    else:
        cliente.salida.output_text = '{"evidencia_suficiente":'
    with pytest.raises(rag.ErrorRAG):
        rag.generar_respuesta("Pregunta", fuentes, cliente)
    assert len(cliente.llamadas) == 1  # Sin llamada adicional para reparar la salida.


def test_error_de_api_no_se_convierte_en_sin_evidencia(fuentes):
    class ClienteConError:
        responses = None
        def __init__(self):
            self.responses = self
        def create(self, **kwargs):
            raise ConnectionError("Error de transporte simulado")
    with pytest.raises(ConnectionError):
        rag.generar_respuesta("Pregunta", fuentes, ClienteConError())


def test_recuperacion_reutiliza_modulos_y_no_reindexa(monkeypatch, tmp_path, resultados):
    eventos = []
    cliente, coleccion, datos = object(), object(), {"dato": "de prueba"}
    monkeypatch.setattr(rag.v, "BASE", tmp_path)
    monkeypatch.setattr(rag.e, "leer_vectores", lambda: datos)
    monkeypatch.setattr(rag.v, "abrir_cliente", lambda: cliente)
    monkeypatch.setattr(rag.v, "obtener_coleccion", lambda c: coleccion)
    def verificar(c, d):
        assert c is coleccion and d is datos
        eventos.append("verificada")
    def consultar(p, c, sin_red, limite):
        assert p == "Pregunta" and c is coleccion and sin_red is True
        assert limite == 6
        assert eventos == ["verificada"]
        eventos.append("consultada")
        return resultados
    def no_sincronizar(*args, **kwargs):
        pytest.fail("El RAG no debe modificar la base")
    monkeypatch.setattr(rag.v, "verificar_coleccion", verificar)
    monkeypatch.setattr(rag.v, "consultar", consultar)
    monkeypatch.setattr(rag.v, "sincronizar", no_sincronizar)
    assert rag.recuperar("Pregunta")[0]["fuente"] == "S1"
    assert eventos == ["verificada", "consultada"]


def test_recuperacion_falla_antes_de_consultar_si_base_invalida(monkeypatch, tmp_path):
    monkeypatch.setattr(rag.v, "BASE", tmp_path)
    monkeypatch.setattr(rag.e, "leer_vectores", lambda: {})
    monkeypatch.setattr(rag.v, "abrir_cliente", lambda: object())
    monkeypatch.setattr(rag.v, "obtener_coleccion", lambda c: object())
    def invalida(*args):
        raise ValueError("Base desactualizada")
    monkeypatch.setattr(rag.v, "verificar_coleccion", invalida)
    monkeypatch.setattr(rag.v, "consultar", lambda *a, **k: pytest.fail("No debe consultar"))
    with pytest.raises(ValueError, match="Base desactualizada"):
        rag.recuperar("Pregunta")


def test_falta_base_no_la_crea(monkeypatch, tmp_path):
    base = tmp_path / "no-existe"
    monkeypatch.setattr(rag.v, "BASE", base)
    with pytest.raises(FileNotFoundError):
        rag.recuperar("Pregunta")
    assert not base.exists()


def test_cli_solo_contexto_no_lee_clave_ni_llama_api(monkeypatch, fuentes, capsys):
    monkeypatch.setattr(sys, "argv", ["rag.py", "--pregunta", "Pregunta", "--solo-contexto"])
    monkeypatch.setattr(rag, "recuperar", lambda p: fuentes)
    monkeypatch.setattr(rag, "crear_cliente", lambda: pytest.fail("No debe crear cliente"))
    monkeypatch.setattr(rag, "generar_respuesta", lambda *a: pytest.fail("No debe llamar API"))
    rag.main()
    salida = capsys.readouterr().out
    assert "MODO LOCAL" in salida
    assert "[S1] lfpc_extracto.pdf" in salida


def test_cli_integra_respuesta_simulada_y_cierra_cliente(monkeypatch, fuentes, respuesta_valida, capsys):
    cliente = ClienteSimulado(respuesta_valida)
    monkeypatch.setattr(sys, "argv", ["rag.py", "--pregunta", "Pregunta", "--proveedor", "openai"])
    monkeypatch.setattr(rag, "recuperar", lambda p: fuentes)
    monkeypatch.setattr(rag, "crear_cliente", lambda proveedor="openai": cliente)
    rag.main()
    salida = capsys.readouterr().out
    assert cliente.cerrado and len(cliente.llamadas) == 1
    assert "FUENTES CITADAS" in salida
    assert "entrada=100 | salida=50" in salida


def test_configuracion_cliente_no_lee_env_real(monkeypatch, tmp_path):
    registro = {}
    modulo_env, modulo_api = ModuleType("dotenv"), ModuleType("openai")
    def cargar(ruta, override):
        registro["ruta"] = ruta
        registro["override"] = override
    def crear(**kwargs):
        registro.update(kwargs)
        return object()
    modulo_env.load_dotenv = cargar
    modulo_api.OpenAI = crear
    monkeypatch.setitem(sys.modules, "dotenv", modulo_env)
    monkeypatch.setitem(sys.modules, "openai", modulo_api)
    monkeypatch.setattr(rag.e, "RAIZ", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "credencial-simulada-no-real")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://no-utilizar.invalid")
    rag.crear_cliente()
    assert registro["ruta"] == tmp_path / ".env"
    assert registro["override"] is False
    assert registro["base_url"] == "https://api.openai.com/v1"
    assert registro["max_retries"] == 0
    assert registro["timeout"] == 60.0
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(rag.ErrorRAG, match="OPENAI_API_KEY"):
        rag.crear_cliente()


@pytest.mark.parametrize("estado", [400, 401, 403, 404, 429, 500])
def test_error_http_no_expone_cuerpo_ni_credencial(estado):
    error = RuntimeError("SECRETO_DE_PRUEBA_Y_CUERPO_HTTP")
    error.status_code = estado
    mensaje = rag.mensaje_error(error)
    assert "SECRETO" not in mensaje and "CUERPO" not in mensaje
    assert mensaje != rag.SIN_EVIDENCIA


def test_timeout_conexion_y_error_generico_sin_detalles():
    for nombre in ["APITimeoutError", "APIConnectionError", "OtroError"]:
        tipo = type(nombre, (Exception,), {})
        assert "SECRETO" not in rag.mensaje_error(tipo("SECRETO"))


def test_acepta_seis_fragmentos_distintos(resultados):
    ejemplo = copy.deepcopy(resultados[0])
    seis = []
    for i in range(6):
        registro = copy.deepcopy(ejemplo)
        registro["id"] = f"fragmento-distinto-{i}"
        seis.append(registro)
    fuentes = rag.preparar_fuentes(seis)
    assert len(fuentes) == 6
    assert fuentes[-1]["fuente"] == "S6"


def test_citas_multifuente_se_reconstruyen_literalmente_sin_error(resultados):
    """Un caso como X01: referencia al PDF y a un registro CSV."""
    pdf = copy.deepcopy(resultados[0])
    csv = copy.deepcopy(resultados[0])
    csv["id"] = "fragmento-csv-e"
    csv["texto"] = (
        "Código de Ética: artículo 6\nRegistro CE-06-e\n\n"
        "**Ambito:** Proveedores adheridos al Código de Ética; adopción voluntaria.\n\n"
        "**Texto:** Cuando ofrezcan garantías deben informar sobre su plazo y restricciones aplicables."
    )
    csv["metadatos"]["archivo"] = "requisitos_tienda.csv"
    csv["metadatos"]["seccion"] = "Registro CE-06-e"
    fuentes = rag.preparar_fuentes([pdf, csv])
    evidencias, _ = rag.preparar_evidencias(fuentes)
    assert evidencias["S1-E1"]["fuente"] == "S1"
    assert evidencias["S2-E2"]["fuente"] == "S2"
    datos = {"evidencia_suficiente": True, "afirmaciones": [{
        "texto": "Los dos documentos contienen requisitos relacionados con garantías.",
        "citas": [{"evidencia_id": "S1-E1"}, {"evidencia_id": "S2-E2"}],
    }]}
    respuesta = rag.validar_respuesta(datos, fuentes)
    assert "[S1] [S2]" in respuesta["respuesta"]
    assert [f["archivo"] for f in respuesta["fuentes"]] == ["lfpc_extracto.pdf", "requisitos_tienda.csv"]
    assert "Cuando ofrezcan garantías" in respuesta["fuentes"][1]["evidencias"][0]


def test_split_de_evidencia_preserva_palabras_y_es_exacto():
    bloque = " ".join(["un_texto_con_palabras_completas"] * 50)
    partes = rag._dividir_evidencia(bloque)
    assert len(partes) > 1
    assert all(len(p) <= rag.MAX_CARACTERES_EVIDENCIA for p in partes)
    assert " ".join(partes) == bloque
    assert all("un_texto_con_palabras_completas" in p for p in partes)


def test_lista_de_evidencias_no_incluye_notas_editoriales(fuentes):
    mapa, para_modelo = rag.preparar_evidencias(fuentes)
    assert all("Documento sintetico para pruebas" not in e["texto"] for e in mapa.values())
    assert all("notas_documento" not in f for f in para_modelo)


def test_rechaza_id_de_evidencia_ajeno_a_la_fuente(fuentes, respuesta_valida):
    respuesta_valida["afirmaciones"][0]["citas"][0]["evidencia_id"] = "S2-E1"
    with pytest.raises(rag.ErrorRAG, match="inventado"):
        rag.validar_respuesta(respuesta_valida, fuentes)


def test_responses_multifuente_simulado_sin_copiar_citas(resultados):
    pdf = copy.deepcopy(resultados[0])
    csv = copy.deepcopy(resultados[0])
    csv["id"] = "csv-6e"
    csv["metadatos"]["archivo"] = "requisitos_tienda.csv"
    csv["metadatos"]["seccion"] = "Registro CE-06-e"
    csv["texto"] = (
        "Código de Ética\nRegistro CE-06-e\n\n"
        "**Ambito:** Proveedores adheridos al código de adopción voluntaria.\n\n"
        "**Texto:** Cuando se ofrezcan garantías se debe informar el plazo y las restricciones."
    )
    fuentes = rag.preparar_fuentes([pdf, csv])
    cliente = ClienteSimulado({
        "evidencia_suficiente": True,
        "afirmaciones": [{
            "texto": "Un documento trata las condiciones y el otro el plazo de las garantías.",
            "citas": [{"evidencia_id": "S1-E1"}, {"evidencia_id": "S2-E2"}],
        }],
    })
    salida = rag.generar_respuesta("Compara las garantías", fuentes, cliente)
    assert len(cliente.llamadas) == 1
    assert [f["fuente"] for f in salida["fuentes"]] == ["S1", "S2"]
    assert "Cuando se ofrezcan garantías" in salida["fuentes"][1]["evidencias"][0]
    assert "[S1] [S2]" in salida["respuesta"]
    entrada = json.loads(cliente.llamadas[0]["input"])
    assert entrada["fuentes"][1]["evidencias"][1]["id"] == "S2-E2"

def test_generar_respuesta_con_gemini_simulado(fuentes, respuesta_valida):
    import json
    from types import SimpleNamespace

    class Modelos:
        def __init__(self):
            self.config = None

        def generate_content(self, model, contents, config):
            self.config = config
            candidato = SimpleNamespace(finish_reason="FinishReason.STOP")
            uso = SimpleNamespace(prompt_token_count=7, candidates_token_count=3)
            return SimpleNamespace(candidates=[candidato], usage_metadata=uso,
                                   text=json.dumps(respuesta_valida))

    modelos = Modelos()
    resultado = rag.generar_respuesta("Pregunta", fuentes, SimpleNamespace(models=modelos), "gemini")
    assert resultado["modelo"] == rag.MODELO_GEMINI
    assert resultado["tokens"] == {"entrada": 7, "salida": 3}
    assert modelos.config.response_mime_type == "application/json"
    assert modelos.config.response_json_schema["required"] == ["evidencia_suficiente", "afirmaciones"]


def test_gemini_rechaza_respuesta_incompleta(fuentes):
    from types import SimpleNamespace

    class Modelos:
        def generate_content(self, model, contents, config):
            candidato = SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS")
            return SimpleNamespace(candidates=[candidato], usage_metadata=None, text="{")

    with pytest.raises(rag.ErrorRAG, match="no completo"):
        rag.generar_respuesta("Pregunta", fuentes, SimpleNamespace(models=Modelos()), "gemini")
