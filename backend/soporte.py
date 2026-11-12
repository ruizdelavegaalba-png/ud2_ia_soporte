"""soporte.py - Backend de soporte técnico con Gemini (UD2 - IA en DAW)."""

import os
import sys
import time
import random
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError


MODELO = "gemini-3.1-flash-lite"
TEMPERATURA = 0.3

SYSTEM_INSTRUCTION = (
    "Eres un agente de atención al cliente de una empresa de comercio "
    "internacional. Tu tarea es analizar la consulta del cliente, "
    "clasificarla en una categoría, asignarle una prioridad y redactar un "
    "borrador de respuesta cordial y profesional. La respuesta sugerida debe "
    "estar SIEMPRE en español, aunque el cliente escriba en inglés u otro idioma."
)

# Solo se reintentan los errores temporales; 400, 401, 403, 404... se lanzan directamente
CODIGOS_REINTENTABLES = {429, 500, 503}

MENSAJES_EJEMPLO = [
    "Hi, I ordered a package three weeks ago (order #48213) and it still "
    "hasn't arrived. The tracking hasn't updated in 10 days. What's going on?",
    "Hola, recibí ayer unas zapatillas pero no me quedan bien. ¿Cómo puedo "
    "hacer la devolución y cuánto tardaréis en devolverme el dinero?",
    "Buenas tardes, estoy interesada en la chaqueta impermeable del catálogo. "
    "¿Qué talla me recomendáis si normalmente uso una M? ¿Tallan grande?",
]


# JSON Schema: obliga a Gemini a devolver exactamente estos campos y valores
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
    "required": ["categoria", "prioridad", "respuesta_sugerida"],
}


def crear_cliente() -> genai.Client:
    """Carga GEMINI_API_KEY desde .env y crea el cliente de Gemini."""
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "ERROR: no se ha encontrado la variable GEMINI_API_KEY.\n"
            "Crea un archivo .env a partir de .env.example y añade tu clave."
        )
        sys.exit(1)

    return genai.Client(api_key=api_key)


def analizar_consulta(cliente: genai.Client, mensaje: str) -> dict:
    """Envía el mensaje a Gemini y devuelve la respuesta JSON como diccionario."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=TEMPERATURA,
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
    )

    respuesta = cliente.models.generate_content(
        model=MODELO,
        contents=mensaje,
        config=config,
    )

    # Si se cortó por el límite de tokens, el JSON estaría incompleto
    if respuesta.candidates:
        motivo = respuesta.candidates[0].finish_reason
        if motivo == types.FinishReason.MAX_TOKENS:
            raise RuntimeError(
                "La respuesta de Gemini se cortó por el límite de tokens "
                "(finish_reason=MAX_TOKENS). El JSON está incompleto."
            )

    if not respuesta.text:
        raise RuntimeError("Gemini no ha devuelto ningún contenido.")

    return json.loads(respuesta.text)


def analizar_con_reintentos(
    cliente: genai.Client,
    mensaje: str,
    max_retries: int = 5,
    base_delay: float = 1.0,
) -> dict:
    """Llama a analizar_consulta() reintentando los errores temporales con backoff y jitter."""
    for intento in range(max_retries + 1):
        try:
            return analizar_consulta(cliente, mensaje)

        except APIError as error:
            if error.code not in CODIGOS_REINTENTABLES:
                raise

            if intento == max_retries:
                print(f"Se han agotado los {max_retries} reintentos.")
                raise

            # Backoff exponencial (1s, 2s, 4s...) + jitter aleatorio para no saturar el servidor
            backoff = base_delay * 2 ** intento
            espera = backoff + random.uniform(0, backoff)

            print(
                f"Error {error.code}. Reintento {intento + 1}/{max_retries} "
                f"en {espera:.2f} segundos..."
            )
            time.sleep(espera)


def mostrar_resultado(mensaje: str, resultado: dict) -> None:
    """Imprime el mensaje original y el JSON formateado."""
    print(f"\nCliente: {mensaje}")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))


def procesar(cliente: genai.Client, mensaje: str) -> None:
    """Analiza un mensaje y muestra el resultado o el error sin cortar el bucle."""
    try:
        resultado = analizar_con_reintentos(cliente, mensaje)
        mostrar_resultado(mensaje, resultado)
    except APIError as error:
        print(f"\nError de la API de Gemini ({error.code}): {error.message}")
    except (RuntimeError, json.JSONDecodeError) as error:
        print(f"\nError al procesar la respuesta: {error}")


def main() -> None:
    """Bucle por consola: analiza mensajes hasta que se escribe 'salir'."""
    cliente = crear_cliente()

    print("=== Soporte técnico - Comercio internacional (Gemini) ===")
    print("Escribe el mensaje del cliente y pulsa Enter.")
    print("  'ejemplos' -> prueba los 3 mensajes de ejemplo")
    print("  'salir'    -> termina el programa")

    while True:
        try:
            mensaje = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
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
