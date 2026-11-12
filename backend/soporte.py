# soporte.py - Backend de soporte técnico con Gemini (UD2 - IA en DAW)

import os
import time
import random
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Cargo las variables del archivo .env
load_dotenv()

MODELO = "gemini-3.1-flash-lite"

INSTRUCCIONES = (
    "Eres un agente de atención al cliente de una empresa de comercio internacional. "
    "Clasifica la consulta del cliente, ponle una prioridad y escribe una respuesta "
    "cordial y profesional. Responde SIEMPRE en español, aunque el cliente escriba en inglés."
)

# Esquema JSON que tiene que cumplir la respuesta de Gemini
ESQUEMA = {
    "type": "OBJECT",
    "properties": {
        "categoria": {
            "type": "STRING",
            "enum": ["incidencia_envio", "devolucion", "consulta_producto", "otro"],
        },
        "prioridad": {
            "type": "STRING",
            "enum": ["alta", "media", "baja"],
        },
        "respuesta_sugerida": {
            "type": "STRING",
        },
    },
    "required": ["categoria", "prioridad", "respuesta_sugerida"],
}

# Errores temporales que sí merece la pena reintentar
ERRORES_REINTENTABLES = [429, 500, 503]

EJEMPLOS = [
    "Hi, I ordered a package three weeks ago and it still hasn't arrived. "
    "The tracking hasn't updated in 10 days. What's going on?",
    "Hola, recibí ayer unas zapatillas pero no me quedan bien. "
    "¿Cómo puedo hacer la devolución?",
    "Buenas tardes, ¿qué talla me recomendáis de la chaqueta impermeable "
    "si normalmente uso una M?",
]


def crear_cliente():
    """Crea el cliente de Gemini con la API key del .env."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("No se ha encontrado GEMINI_API_KEY.")
        print("Crea el archivo .env a partir de .env.example y pon tu clave.")
        exit()
    return genai.Client(api_key=api_key)


def analizar_mensaje(cliente, mensaje):
    """Manda el mensaje a Gemini y devuelve un diccionario con la respuesta."""
    configuracion = types.GenerateContentConfig(
        system_instruction=INSTRUCCIONES,
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=ESQUEMA,
    )

    respuesta = cliente.models.generate_content(
        model=MODELO,
        contents=mensaje,
        config=configuracion,
    )

    # Si se ha cortado por el límite de tokens el JSON estará incompleto
    motivo = respuesta.candidates[0].finish_reason
    if motivo == types.FinishReason.MAX_TOKENS:
        raise Exception("La respuesta se ha cortado por el límite de tokens.")

    return json.loads(respuesta.text)


def analizar_con_reintentos(cliente, mensaje, max_retries=5, base_delay=1.0):
    """Llama a analizar_mensaje y reintenta si hay un error temporal."""
    for intento in range(max_retries + 1):
        try:
            return analizar_mensaje(cliente, mensaje)
        except APIError as error:
            # Si no es un error temporal o ya no quedan intentos, lanzo el error
            if error.code not in ERRORES_REINTENTABLES or intento == max_retries:
                raise

            # Backoff exponencial (1, 2, 4, 8...) más un jitter aleatorio
            backoff = base_delay * 2 ** intento
            espera = backoff + random.uniform(0, backoff)
            print("Error", error.code, "- reintento", intento + 1, "de", max_retries,
                  "- esperando", round(espera, 2), "segundos")
            time.sleep(espera)


def procesar(cliente, mensaje):
    """Analiza un mensaje y muestra el resultado."""
    print("\nCliente:", mensaje)
    try:
        resultado = analizar_con_reintentos(cliente, mensaje)
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
    except Exception as error:
        print("Error:", error)


def main():
    """Menú principal del programa."""
    cliente = crear_cliente()

    while True:
        print("\n===== SOPORTE TÉCNICO =====")
        print("1. Escribir una consulta")
        print("2. Probar los mensajes de ejemplo")
        print("3. Salir")
        opcion = input("Elige una opción: ")

        if opcion == "1":
            mensaje = input("Mensaje del cliente: ")
            if mensaje.strip() != "":
                procesar(cliente, mensaje)
        elif opcion == "2":
            for ejemplo in EJEMPLOS:
                procesar(cliente, ejemplo)
        elif opcion == "3" or opcion.lower() == "salir":
            print("¡Hasta luego!")
            break
        else:
            print("Opción no válida.")


if __name__ == "__main__":
    main()
