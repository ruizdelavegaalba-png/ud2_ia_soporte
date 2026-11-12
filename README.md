# ud2-ia-soporte

Práctica de DAW sobre IA: un traductor offline en el navegador con **Transformers.js** y un backend de soporte en Python que usa la API de **Gemini**.

## Requisitos

## Instalación

## Uso del frontend

## Uso del backend

El backend (`backend/soporte.py`) es un servicio de soporte para una empresa de comercio internacional. Analiza la consulta de un cliente (en español o inglés) con el modelo `gemini-3.1-flash-lite` y devuelve un JSON con `categoria`, `prioridad` y `respuesta_sugerida` (siempre en español).

### 1. Crear el archivo `.env`

Copia la plantilla y pon tu clave de Gemini (se consigue en Google AI Studio):

```bash
cp .env.example .env
```

```
GEMINI_API_KEY=tu_api_key_aqui
```

> El archivo `.env` está en `.gitignore`, así que **nunca se sube al repositorio**.

### 2. Activar el entorno virtual (Git Bash)

Desde la raíz del proyecto:

```bash
python -m venv venv            # solo la primera vez
source venv/Scripts/activate
```

### 3. Instalar dependencias

```bash
pip install -r backend/requirements.txt
```

### 4. Ejecutar

```bash
python backend/soporte.py
```

En el programa:

- Escribe el mensaje de un cliente y pulsa Enter para ver el JSON con el análisis.
- Escribe `ejemplos` para probar de golpe los 3 mensajes de ejemplo.
- Escribe `salir` para terminar.

Ejemplo de salida:

```json
{
  "categoria": "incidencia_envio",
  "prioridad": "alta",
  "respuesta_sugerida": "Estimado cliente, lamentamos sinceramente el retraso de su pedido..."
}
```

Si la API devuelve un error temporal (429, 500 o 503), el programa reintenta hasta 5 veces con backoff exponencial y jitter, mostrando en consola cada reintento.
