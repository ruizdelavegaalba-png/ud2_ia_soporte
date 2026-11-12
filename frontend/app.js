// app.js - Lógica del traductor offline con Transformers.js (UD2 - IA en DAW)

// Versión 3.x fijada para que una actualización no rompa el proyecto
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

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

// WebGPU: GPU con precisión completa. WASM: CPU con modelo cuantizado a 8 bits.
const OPCIONES_BACKEND = {
  webgpu: { device: "webgpu", dtype: "fp32" },
  wasm: { device: "wasm", dtype: "q8" },
};

let direccionActual = "en-es";

// Caché de modelos: cada dirección se carga una sola vez y se reutiliza
const cacheModelos = new Map();

// Si WebGPU falla una vez, los siguientes modelos se cargan directamente con WASM
let webgpuHaFallado = false;

const webgpuDisponible = detectarWebGPU();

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

// --- Detección de WebGPU ---

async function detectarWebGPU() {
  // No basta con que exista navigator.gpu: también tiene que haber un adaptador real
  if (!("gpu" in navigator)) {
    return false;
  }
  try {
    const adaptador = await navigator.gpu.requestAdapter();
    return adaptador !== null;
  } catch {
    return false;
  }
}

async function elegirBackend() {
  const hayWebGPU = await webgpuDisponible;
  return hayWebGPU && !webgpuHaFallado ? "webgpu" : "wasm";
}

// --- Carga de modelos ---

async function cargarModelo(direccion, backend) {
  const { modelo } = DIRECCIONES[direccion];

  // El progreso global suma lo descargado de todos los archivos del modelo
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
    session_options: { logSeverityLevel: 3 }, // Oculta los avisos internos de onnxruntime
  });
}

async function obtenerTraductor(direccion) {
  // Caché: si ya está cargado, se reutiliza
  if (cacheModelos.has(direccion)) {
    return cacheModelos.get(direccion);
  }

  let backend = await elegirBackend();
  let traductor;

  try {
    traductor = await cargarModelo(direccion, backend);
  } catch (error) {
    if (backend !== "webgpu") {
      throw error;
    }
    // Fallback: si WebGPU falla al cargar, se reintenta automáticamente con WASM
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

async function liberarModelo(traductor) {
  try {
    await traductor.dispose();
  } catch {
    // No es crítico si no se puede liberar
  }
}

// --- Traducción ---

async function ejecutarTraduccion(traductor, texto) {
  // Se traduce línea a línea para conservar los saltos de línea
  const lineas = texto.split("\n");
  const conContenido = lineas.filter((linea) => linea.trim() !== "");

  const salida = await traductor(conContenido);
  const traducciones = salida.map((item) => item.translation_text);

  let i = 0;
  return lineas.map((linea) => (linea.trim() === "" ? linea : traducciones[i++])).join("\n");
}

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
    // Fallback: si WebGPU falla al traducir, se carga la versión WASM y se repite
    console.warn("WebGPU ha fallado al traducir, se reintenta con WASM.", error);
    webgpuHaFallado = true;
    cacheModelos.delete(direccion);
    await liberarModelo(traductor);

    mostrarEstado("WebGPU ha fallado, cargando versión WASM… 0%");
    const nuevo = await obtenerTraductor(direccion);
    mostrarEstado("Traduciendo…");
    return ejecutarTraduccion(nuevo.traductor, texto);
  }
}

// --- Interfaz ---

function mostrarEstado(texto, tipo = "") {
  ui.estadoTexto.textContent = texto;
  ui.estado.className = `estado ${tipo}`.trim();
  ui.progreso.hidden = true;
}

function mostrarProgreso(porcentaje) {
  ui.estadoTexto.textContent = `Cargando modelo… ${porcentaje}%`;
  ui.estado.className = "estado";
  ui.progreso.hidden = false;
  ui.progresoBarra.style.width = `${porcentaje}%`;
}

function mostrarBackend(backend) {
  if (backend === "webgpu") {
    ui.backend.textContent = "Backend: WebGPU";
    ui.backend.title = "El modelo se ejecuta en la GPU";
  } else {
    ui.backend.textContent = webgpuHaFallado ? "Backend: WASM (fallback)" : "Backend: WASM";
    ui.backend.title = "El modelo se ejecuta en la CPU con WebAssembly";
  }
}

function setOcupado(ocupado) {
  ui.btnTraducir.disabled = ocupado;
  ui.btnCambiar.disabled = ocupado;
  ui.btnCopiar.disabled = ocupado || ui.resultado.textContent === "";
}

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

function actualizarTextosDireccion() {
  const d = DIRECCIONES[direccionActual];
  ui.textoDireccion.textContent = d.etiqueta;
  ui.idiomaOrigen.textContent = d.origen;
  ui.idiomaDestino.textContent = d.destino;
  ui.etiquetaEntrada.textContent = d.etiquetaEntrada;
  ui.etiquetaResultado.textContent = d.etiquetaResultado;
  ui.entrada.placeholder = d.placeholder;

  if (cacheModelos.has(direccionActual)) {
    mostrarBackend(cacheModelos.get(direccionActual).backend);
  }
}

// --- Eventos ---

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

function alPulsarTecla(evento) {
  if (evento.key === "Enter" && (evento.ctrlKey || evento.metaKey)) {
    evento.preventDefault();
    if (!ui.btnTraducir.disabled) {
      alPulsarTraducir();
    }
  }
}

// --- Inicialización ---

function iniciar() {
  ui.btnTraducir.addEventListener("click", alPulsarTraducir);
  ui.btnCambiar.addEventListener("click", alCambiarDireccion);
  ui.btnCopiar.addEventListener("click", alCopiar);
  ui.entrada.addEventListener("keydown", alPulsarTecla);

  // Red de seguridad: ninguna promesa rechazada queda sin capturar
  window.addEventListener("unhandledrejection", (evento) => {
    evento.preventDefault();
    console.warn("Error no controlado:", evento.reason);
    mostrarEstado(mensajeDeError(evento.reason), "error");
    setOcupado(false);
  });

  actualizarTextosDireccion();
  webgpuDisponible.then((hayWebGPU) => mostrarBackend(hayWebGPU ? "webgpu" : "wasm"));
  mostrarEstado("Listo. El modelo se descargará la primera vez que traduzcas.");
}

iniciar();
