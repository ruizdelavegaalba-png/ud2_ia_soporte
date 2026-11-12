# ud2-ia-soporte

Práctica de DAW sobre IA: un traductor offline en el navegador con **Transformers.js** y un backend de soporte en Python que usa la API de **Gemini**.

## Requisitos

## Instalación

## Uso del frontend

El frontend (`frontend/`) es un traductor **inglés ⇄ español** que ejecuta los modelos `Xenova/opus-mt-en-es` y `Xenova/opus-mt-es-en` **dentro del navegador** con Transformers.js. No usa ninguna API externa: el texto nunca sale del equipo.

### Abrir con Live Server

1. Abre la carpeta del proyecto en VS Code con la extensión **Live Server** instalada.
2. Clic derecho sobre `frontend/index.html` → **Open with Live Server**.
3. Se abrirá en `http://127.0.0.1:5500/frontend/index.html`.

> **No lo abras con doble clic** (`file://`). WebGPU, los módulos ES y la caché del navegador necesitan un *contexto seguro*: `localhost` o HTTPS.

### Funcionamiento

- **Primera traducción:** se descarga el modelo de esa dirección desde Hugging Face (verás *Cargando modelo… X%* con barra de progreso). Después queda en la **caché del navegador**, así que las siguientes veces carga casi al instante y funciona sin conexión.
- **Cambio de dirección (⇄):** alterna EN → ES / ES → EN. Cada modelo se carga solo la primera vez que se usa y se guarda en memoria para no volver a cargarlo.
- **WebGPU o WASM:** la insignia de la cabecera indica el backend. Si el navegador tiene WebGPU con una GPU compatible se usa la GPU (`fp32`); si no, o si WebGPU falla al cargar o traducir, se pasa automáticamente a WebAssembly en la CPU (modelo cuantizado `q8`).
- **Copiar:** el botón **Copiar** copia el resultado al portapapeles.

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

El programa muestra un menú:

```
===== SOPORTE TÉCNICO =====
1. Escribir una consulta
2. Probar los mensajes de ejemplo
3. Salir
```

- **1:** escribes el mensaje de un cliente y se muestra el JSON con el análisis.
- **2:** prueba de golpe los 3 mensajes de ejemplo.
- **3** (o `salir`): termina el programa.

Ejemplo de salida:

```json
{
  "categoria": "incidencia_envio",
  "prioridad": "alta",
  "respuesta_sugerida": "Estimado cliente, lamentamos sinceramente el retraso de su pedido..."
}
```

Si la API devuelve un error temporal (429, 500 o 503), el programa reintenta hasta 5 veces con backoff exponencial y jitter, mostrando en consola cada reintento.
