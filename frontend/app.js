// app.js - Lógica del traductor offline con Transformers.js (UD2 - IA en DAW)
//
// Los modelos de traducción se descargan una vez desde Hugging Face y se
// ejecutan EN EL NAVEGADOR (WebGPU si está disponible, si no WASM).
// No se llama a ninguna API externa: el texto nunca sale del equipo.

// Importamos pipeline desde el CDN de jsDelivr con la versión 3.x FIJADA,
// para que el proyecto no se rompa si sale una versión nueva incompatible.
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

// ---------------------------------------------------------------------------
// 1. CONFIGURACIÓN
// ---------------------------------------------------------------------------

// Datos de cada dirección de traducción: modelo y textos de la interfaz
const DIRECCIONES = {
  "en-es": {
    modelo: "Xenova/opus-mt-en-es",
    etiqueta: "EN → ES",
    origen: "Inglés",
    destino: "Español",
    etiquetaEntrada: "Texto en inglés",
    etiquetaResultado: "Traducción al español",
    placeholder: "Write the text you want to translate…",
  },
  "es-en": {
    modelo: "Xenova/opus-mt-es-en",
    etiqueta: "ES → EN",
    origen: "Español",
    destino: "Inglés",
    etiquetaEntrada: "Texto en español",
    etiquetaResultado: "Traducción al inglés",
    placeholder: "Escribe el texto que quieres traducir…",
  },
};

// Opciones de carga según el backend:
//  - WebGPU usa la GPU y el modelo en precisión completa (fp32).
//  - WASM usa la CPU con el modelo cuantizado a 8 bits (q8): pesa menos y va más rápido en CPU.
const OPCIONES_BACKEND = {
  webgpu: { device: "webgpu", dtype: "fp32" },
  wasm: { device: "wasm", dtype: "q8" },
};

// ---------------------------------------------------------------------------
// 2. ESTADO DE LA APLICACIÓN
// ---------------------------------------------------------------------------

let direccionActual = "en-es";

// Caché de modelos ya cargados: dirección -> { traductor, backend }.
// Así cada modelo se carga solo la primera vez que se necesita y, al cambiar
// de dirección y volver, se reutiliza sin descargarlo ni inicializarlo otra vez.
const cacheModelos = new Map();

// Si WebGPU falla una vez, lo recordamos y usamos WASM para los siguientes modelos
let webgpuHaFallado = false;

// Promesa con el resultado de la detección de WebGPU (se calcula una sola vez)
const webgpuDisponible = detectarWebGPU();

// ---------------------------------------------------------------------------
// 3. REFERENCIAS AL DOM
// ---------------------------------------------------------------------------

const $ = (id) => document.getElementById(id);

const ui = {
  backend: $("backend"),
  btnCambiar: $("btn-cambiar"),
  textoDireccion: $("texto-direccion"),
  idiomaOrigen: $("idioma-origen"),
  idiomaDestino: $("idioma-destino"),
  etiquetaEntrada: $("etiqueta-entrada"),
  entrada: $("entrada"),
  btnTraducir: $("btn-traducir"),
  estado: $("estado"),
  estadoTexto: $("estado-texto"),
  progreso: $("progreso"),
  progresoBarra: $("progreso-barra"),
  etiquetaResultado: $("etiqueta-resultado"),
  btnCopiar: $("btn-copiar"),
  resultado: $("resultado"),
};

// ---------------------------------------------------------------------------
// 4. DETECCIÓN DE WEBGPU
// ---------------------------------------------------------------------------

/**
 * Comprueba si WebGPU se puede usar DE VERDAD.
 *
 * No basta con que exista navigator.gpu: algunos navegadores lo exponen pero
 * no tienen una GPU compatible (o está desactivada), y entonces
 * requestAdapter() devuelve null. Por eso hacemos las dos comprobaciones.
 */
async function detectarWebGPU() {
  // 1) ¿El navegador conoce la API WebGPU?
  if (!("gpu" in navigator)) {
    return false;
  }
  // 2) ¿Hay un adaptador (GPU) real disponible?
  try {
    const adaptador = await navigator.gpu.requestAdapter();
    return adaptador !== null;
  } catch {
    // requestAdapter() puede lanzar en algunos entornos: lo tratamos como "no disponible"
    return false;
  }
}

/** Decide qué backend usar para cargar el siguiente modelo. */
async function elegirBackend() {
  const hayWebGPU = await webgpuDisponible;
  return hayWebGPU && !webgpuHaFallado ? "webgpu" : "wasm";
}

// ---------------------------------------------------------------------------
// 5. CARGA DE MODELOS (PATRÓN PIPELINE + CACHÉ + FALLBACK)
// ---------------------------------------------------------------------------

/**
 * Crea el pipeline de traducción para una dirección y un backend concretos,
 * informando del progreso de descarga en la interfaz.
 */
async function cargarModelo(direccion, backend) {
  const { modelo } = DIRECCIONES[direccion];

  // Un modelo son varios archivos (encoder, decoder, tokenizer, config...).
  // Guardamos lo descargado de cada uno para calcular un porcentaje global.
  const archivos = new Map();

  const progress_callback = (info) => {
    if (info.status === "progress" && info.total) {
      archivos.set(info.file, { cargado: info.loaded, total: info.total });
      let cargado = 0;
      let total = 0;
      for (const archivo of archivos.values()) {
        cargado += archivo.cargado;
        total += archivo.total;
      }
      mostrarProgreso(Math.round((cargado / total) * 100));
    }
  };

  mostrarProgreso(0);
  return pipeline("translation", modelo, {
    ...OPCIONES_BACKEND[backend],
    progress_callback,
    // onnxruntime escribe avisos internos con console.error (p. ej. que algunas
    // operaciones de forma se ejecutan en CPU). No son errores: mostramos solo
    // los errores reales (nivel 3 = error).
    session_options: { logSeverityLevel: 3 },
  });
}

/**
 * Devuelve el traductor de una dirección, cargándolo solo si no está en caché.
 *
 * FALLBACK TRANSPARENTE: si se intenta con WebGPU y la carga falla,
 * se vuelve a intentar automáticamente con WASM sin que el usuario haga nada.
 */
async function obtenerTraductor(direccion) {
  if (cacheModelos.has(direccion)) {
    return cacheModelos.get(direccion);
  }

  let backend = await elegirBackend();
  let traductor;

  try {
    traductor = await cargarModelo(direccion, backend);
  } catch (error) {
    if (backend !== "webgpu") {
      throw error; // Si ya era WASM no hay alternativa: mostramos el error
    }
    // Falló WebGPU: lo marcamos y reintentamos con WASM
    console.warn("WebGPU no ha podido cargar el modelo, se usa WASM.", error);
    webgpuHaFallado = true;
    backend = "wasm";
    traductor = await cargarModelo(direccion, backend);
  }

  const entrada = { traductor, backend };
  cacheModelos.set(direccion, entrada);
  mostrarBackend(backend);
  return entrada;
}

/** Libera un modelo de la memoria (sobre todo importante en la GPU). */
async function liberarModelo(traductor) {
  try {
    await traductor.dispose();
  } catch {
    // Si no se puede liberar no es grave: lo ignoramos
  }
}

// ---------------------------------------------------------------------------
// 6. TRADUCCIÓN
// ---------------------------------------------------------------------------

/**
 * Traduce el texto línea a línea (los modelos opus-mt trabajan mejor con
 * frases cortas) y conserva los saltos de línea originales.
 */
async function ejecutarTraduccion(traductor, texto) {
  const lineas = texto.split("\n");
  const conContenido = lineas.filter((linea) => linea.trim() !== "");

  // El pipeline acepta un array y devuelve [{ translation_text }, ...]
  const salida = await traductor(conContenido);
  const traducciones = salida.map((item) => item.translation_text);

  // Reconstruimos el texto respetando las líneas vacías
  let i = 0;
  return lineas.map((linea) => (linea.trim() === "" ? linea : traducciones[i++])).join("\n");
}

/**
 * Traduce con el modelo de la dirección actual.
 *
 * FALLBACK TRANSPARENTE (2ª parte): a veces WebGPU carga bien el modelo pero
 * falla al ejecutarlo (memoria, drivers, operaciones no soportadas...).
 * En ese caso descartamos el modelo WebGPU, cargamos la versión WASM y
 * repetimos la traducción automáticamente.
 */
async function traducirTexto(texto) {
  const direccion = direccionActual;
  const { traductor, backend } = await obtenerTraductor(direccion);

  mostrarEstado("Traduciendo…");
  try {
    return await ejecutarTraduccion(traductor, texto);
  } catch (error) {
    if (backend !== "webgpu") {
      throw error;
    }
    console.warn("WebGPU ha fallado al traducir, se reintenta con WASM.", error);
    webgpuHaFallado = true;
    cacheModelos.delete(direccion);
    await liberarModelo(traductor);

    mostrarEstado("WebGPU ha fallado, cargando versión WASM… 0%");
    const nuevo = await obtenerTraductor(direccion); // Ahora elegirá WASM
    mostrarEstado("Traduciendo…");
    return ejecutarTraduccion(nuevo.traductor, texto);
  }
}

// ---------------------------------------------------------------------------
// 7. INTERFAZ: ESTADO, PROGRESO Y BOTONES
// ---------------------------------------------------------------------------

/** Muestra un mensaje en el indicador de estado. tipo: "" | "ok" | "error" */
function mostrarEstado(texto, tipo = "") {
  ui.estadoTexto.textContent = texto;
  ui.estado.className = `estado ${tipo}`.trim();
  ui.progreso.hidden = true;
}

/** Muestra "Cargando modelo... X%" y actualiza la barra de progreso. */
function mostrarProgreso(porcentaje) {
  ui.estadoTexto.textContent = `Cargando modelo… ${porcentaje}%`;
  ui.estado.className = "estado";
  ui.progreso.hidden = false;
  ui.progresoBarra.style.width = `${porcentaje}%`;
}

/** Indica en la cabecera qué backend se está usando. */
function mostrarBackend(backend) {
  if (backend === "webgpu") {
    ui.backend.textContent = "Backend: WebGPU";
    ui.backend.title = "El modelo se ejecuta en la GPU";
  } else {
    ui.backend.textContent = webgpuHaFallado ? "Backend: WASM (fallback)" : "Backend: WASM";
    ui.backend.title = "El modelo se ejecuta en la CPU con WebAssembly";
  }
  ui.backend.classList.toggle("webgpu", backend === "webgpu");
}

/** Deshabilita los botones mientras se carga o traduce. */
function setOcupado(ocupado) {
  ui.btnTraducir.disabled = ocupado;
  ui.btnCambiar.disabled = ocupado;
  ui.btnCopiar.disabled = ocupado || ui.resultado.textContent === "";
}

/** Convierte un error técnico en un mensaje legible para el usuario. */
function mensajeDeError(error) {
  const texto = String(error?.message ?? error);
  if (/fetch|network|Failed to load|404/i.test(texto)) {
    return "No se ha podido descargar el modelo. Comprueba tu conexión a internet e inténtalo de nuevo.";
  }
  if (/memory|OOM|allocation/i.test(texto)) {
    return "No hay memoria suficiente para ejecutar el modelo. Cierra otras pestañas e inténtalo de nuevo.";
  }
  return `Ha ocurrido un error al traducir: ${texto}`;
}

/** Actualiza etiquetas, placeholder y botón según la dirección actual. */
function actualizarTextosDireccion() {
  const d = DIRECCIONES[direccionActual];
  ui.textoDireccion.textContent = d.etiqueta;
  ui.idiomaOrigen.textContent = d.origen;
  ui.idiomaDestino.textContent = d.destino;
  ui.etiquetaEntrada.textContent = d.etiquetaEntrada;
  ui.etiquetaResultado.textContent = d.etiquetaResultado;
  ui.entrada.placeholder = d.placeholder;

  // Si el modelo de esta dirección ya está cargado, mostramos su backend
  if (cacheModelos.has(direccionActual)) {
    mostrarBackend(cacheModelos.get(direccionActual).backend);
  }
}

// ---------------------------------------------------------------------------
// 8. MANEJADORES DE EVENTOS
// ---------------------------------------------------------------------------

/** Botón "Traducir" (y atajo Ctrl+Enter). */
async function alPulsarTraducir() {
  const texto = ui.entrada.value.trim();
  if (!texto) {
    mostrarEstado("Escribe un texto para traducir.", "error");
    ui.entrada.focus();
    return;
  }

  setOcupado(true);
  try {
    ui.resultado.textContent = await traducirTexto(texto);
    mostrarEstado("Listo", "ok");
  } catch (error) {
    console.error("Error al traducir:", error);
    mostrarEstado(mensajeDeError(error), "error");
  } finally {
    setOcupado(false);
  }
}

/** Botón de cambio de dirección: intercambia idiomas y, si hay traducción, la pasa a la entrada. */
function alCambiarDireccion() {
  direccionActual = direccionActual === "en-es" ? "es-en" : "en-es";

  const traduccion = ui.resultado.textContent;
  if (traduccion) {
    ui.entrada.value = traduccion;
    ui.resultado.textContent = "";
  }

  actualizarTextosDireccion();
  setOcupado(false);
  mostrarEstado("Listo");
}

/** Botón "Copiar": copia la traducción al portapapeles. */
async function alCopiar() {
  const texto = ui.resultado.textContent;
  if (!texto) return;

  try {
    await navigator.clipboard.writeText(texto);
    ui.btnCopiar.textContent = "¡Copiado!";
  } catch {
    ui.btnCopiar.textContent = "No se pudo copiar";
  }
  setTimeout(() => {
    ui.btnCopiar.textContent = "Copiar";
  }, 1500);
}

/** Atajo de teclado: Ctrl+Enter (o Cmd+Enter en Mac) traduce. */
function alPulsarTecla(evento) {
  if (evento.key === "Enter" && (evento.ctrlKey || evento.metaKey)) {
    evento.preventDefault();
    if (!ui.btnTraducir.disabled) {
      alPulsarTraducir();
    }
  }
}

// ---------------------------------------------------------------------------
// 9. INICIALIZACIÓN
// ---------------------------------------------------------------------------

function iniciar() {
  ui.btnTraducir.addEventListener("click", alPulsarTraducir);
  ui.btnCambiar.addEventListener("click", alCambiarDireccion);
  ui.btnCopiar.addEventListener("click", alCopiar);
  ui.entrada.addEventListener("keydown", alPulsarTecla);

  // Red de seguridad: cualquier promesa rechazada que se escape se muestra
  // en la interfaz en lugar de quedar como error sin capturar en consola.
  window.addEventListener("unhandledrejection", (evento) => {
    evento.preventDefault();
    console.warn("Error no controlado:", evento.reason);
    mostrarEstado(mensajeDeError(evento.reason), "error");
    setOcupado(false);
  });

  actualizarTextosDireccion();

  // Mostramos el backend previsto en cuanto termina la detección de WebGPU
  webgpuDisponible.then((hayWebGPU) => mostrarBackend(hayWebGPU ? "webgpu" : "wasm"));

  mostrarEstado("Listo. El modelo se descargará la primera vez que traduzcas.");
}

iniciar();
