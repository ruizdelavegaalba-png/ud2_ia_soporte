"""
soporte.py - Backend de soporte técnico con Gemini (UD2 - IA en DAW).

Servicio de atención al cliente para una empresa de comercio internacional.
Recibe consultas en español o inglés y devuelve, en formato JSON:
  - la categoría de la consulta,
  - su prioridad,
  - un borrador de respuesta cordial SIEMPRE en español.
"""

import os
import sys
import time
import random
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError


# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN
# ---------------------------------------------------------------------------

# Modelo de Gemini que vamos a usar
MODELO = "gemini-3.1-flash-lite"

# Temperatura baja: respuestas más coherentes y menos "creativas",
# que es lo que interesa en un servicio de soporte
TEMPERATURA = 0.3

# Instrucción de sistema: define el papel del modelo en todas las peticiones
SYSTEM_INSTRUCTION = (
    "Eres un agente de atención al cliente de una empresa de comercio "
    "internacional. Tu tarea es analizar la consulta del cliente, "
    "clasificarla en una categoría, asignarle una prioridad y redactar un "
    "borrador de respuesta cordial y profesional. La respuesta sugerida debe "
    "estar SIEMPRE en español, aunque el cliente escriba en inglés u otro idioma."
)

# Códigos HTTP que consideramos errores TEMPORALES (merece la pena reintentar):
#   429 = demasiadas peticiones (límite de cuota)
#   500 = error interno del servidor
#   503 = servicio no disponible / sobrecargado
# El resto (400, 401, 403, 404...) son errores de nuestra petición o de
# permisos: reintentar no los arregla, así que se lanzan directamente.
CODIGOS_REINTENTABLES = {429, 500, 503}

# Mensajes de ejemplo para probar el servicio de golpe
MENSAJES_EJEMPLO = [
    "Hi, I ordered a package three weeks ago (order #48213) and it still "
    "hasn't arrived. The tracking hasn't updated in 10 days. What's going on?",
    "Hola, recibí ayer unas zapatillas pero no me quedan bien. ¿Cómo puedo "
    "hacer la devolución y cuánto tardaréis en devolverme el dinero?",
    "Buenas tardes, estoy interesada en la chaqueta impermeable del catálogo. "
    "¿Qué talla me recomendáis si normalmente uso una M? ¿Tallan grande?",
]


# ---------------------------------------------------------------------------
# 2. JSON SCHEMA DE LA RESPUESTA
# ---------------------------------------------------------------------------
# Obligamos a Gemini a devolver exactamente esta estructura. Al ir en la
# configuración (response_schema) y no solo en el prompt, el modelo no puede
# inventarse campos ni valores fuera de los enum.

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "categoria": {
            "type": "STRING",
            "enum": ["incidencia_envio", "devolucion", "consulta_producto", "otro"],
            "description": "Tipo de consulta del cliente.",
        },
        "prioridad": {
            "type": "STRING",
            "enum": ["alta", "media", "baja"],
            "description": "Urgencia con la que hay que atender la consulta.",
        },
        "respuesta_sugerida": {
            "type": "STRING",
            "description": "Borrador de respuesta cordial y profesional en español.",
        },
    },
    # Los tres campos son obligatorios
    "required": ["categoria", "prioridad", "respuesta_sugerida"],
}


# ---------------------------------------------------------------------------
# 3. CLIENTE DE GEMINI (API KEY SEGURA)
# ---------------------------------------------------------------------------

def crear_cliente() -> genai.Client:
    """Carga la API key desde .env y crea el cliente de Gemini.

    La clave nunca se imprime ni se escribe en el código: se lee de la
    variable de entorno GEMINI_API_KEY, que viene del archivo .env
    (excluido del repositorio mediante .gitignore).
    """
    # Lee el archivo .env y carga sus variables en el entorno del proceso
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        # Mensaje claro SIN mostrar ningún valor y salimos del programa
        print(
            "ERROR: no se ha encontrado la variable GEMINI_API_KEY.\n"
            "Crea un archivo .env a partir de .env.example y añade tu clave."
        )
        sys.exit(1)

    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# 4. LLAMADA A GEMINI CON SALIDA ESTRUCTURADA
# ---------------------------------------------------------------------------

def analizar_consulta(cliente: genai.Client, mensaje: str) -> dict:
    """Envía el mensaje del cliente a Gemini y devuelve el JSON como diccionario."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=TEMPERATURA,
        response_mime_type="application/json",  # Queremos JSON, no texto libre
        response_schema=RESPONSE_SCHEMA,        # ...y con esta estructura exacta
    )

    respuesta = cliente.models.generate_content(
        model=MODELO,
        contents=mensaje,
        config=config,
    )

    # Comprobamos por qué terminó de generar el modelo. Si se cortó por el
    # límite de tokens, el JSON estará incompleto y json.loads fallaría.
    if respuesta.candidates:
        motivo = respuesta.candidates[0].finish_reason
        if motivo == types.FinishReason.MAX_TOKENS:
            raise RuntimeError(
                "La respuesta de Gemini se cortó por el límite de tokens "
                "(finish_reason=MAX_TOKENS). El JSON está incompleto."
            )

    if not respuesta.text:
        raise RuntimeError("Gemini no ha devuelto ningún contenido.")

    # Convertimos el texto JSON en un diccionario de Python
    return json.loads(respuesta.text)


# ---------------------------------------------------------------------------
# 5. REINTENTOS CON BACKOFF EXPONENCIAL Y JITTER
# ---------------------------------------------------------------------------

def analizar_con_reintentos(
    cliente: genai.Client,
    mensaje: str,
    max_retries: int = 5,
    base_delay: float = 1.0,
) -> dict:
    """Llama a analizar_consulta() reintentando solo los errores temporales.

    Backoff exponencial: la espera se duplica en cada intento (1s, 2s, 4s...).
    Jitter: se suma un tiempo aleatorio para que, si muchos clientes fallan a
    la vez, no reintenten todos en el mismo instante y saturen el servidor.
    """
    for intento in range(max_retries + 1):
        try:
            return analizar_consulta(cliente, mensaje)

        except APIError as error:
            # Errores permanentes (400, 401, 403, 404...): no tiene sentido reintentar
            if error.code not in CODIGOS_REINTENTABLES:
                raise

            # Si ya hemos agotado los reintentos, lanzamos el último error
            if intento == max_retries:
                print(f"Se han agotado los {max_retries} reintentos.")
                raise

            # Espera = base_delay * 2^intento + jitter aleatorio entre 0 y backoff
            backoff = base_delay * 2 ** intento
            espera = backoff + random.uniform(0, backoff)

            print(
                f"Error {error.code}. Reintento {intento + 1}/{max_retries} "
                f"en {espera:.2f} segundos..."
            )
            time.sleep(espera)


# ---------------------------------------------------------------------------
# 6. FUNCIÓN PRINCIPAL (BUCLE POR CONSOLA)
# ---------------------------------------------------------------------------

def mostrar_resultado(mensaje: str, resultado: dict) -> None:
    """Imprime el mensaje original y el JSON formateado (con tildes y eñes)."""
    print(f"\nCliente: {mensaje}")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))


def procesar(cliente: genai.Client, mensaje: str) -> None:
    """Analiza un mensaje y muestra el resultado, sin romper el bucle si falla."""
    try:
        resultado = analizar_con_reintentos(cliente, mensaje)
        mostrar_resultado(mensaje, resultado)
    except APIError as error:
        print(f"\nError de la API de Gemini ({error.code}): {error.message}")
    except (RuntimeError, json.JSONDecodeError) as error:
        print(f"\nError al procesar la respuesta: {error}")


def main() -> None:
    cliente = crear_cliente()

    print("=== Soporte técnico - Comercio internacional (Gemini) ===")
    print("Escribe el mensaje del cliente y pulsa Enter.")
    print("  'ejemplos' -> prueba los 3 mensajes de ejemplo")
    print("  'salir'    -> termina el programa")

    while True:
        try:
            mensaje = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+C / Ctrl+D también cierran el programa limpiamente
            print()
            break

        if not mensaje:
            continue
        if mensaje.lower() == "salir":
            break
        if mensaje.lower() == "ejemplos":
            for ejemplo in MENSAJES_EJEMPLO:
                procesar(cliente, ejemplo)
            continue

        procesar(cliente, mensaje)

    print("¡Hasta luego!")


if __name__ == "__main__":
    main()
