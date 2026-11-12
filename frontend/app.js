// app.js - Traductor offline con Transformers.js (UD2 - IA en DAW)

import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

// Elementos de la página
const botonTraducir = document.getElementById("btn-traducir");
const botonCambiar = document.getElementById("btn-cambiar");
const botonCopiar = document.getElementById("btn-copiar");
const textoEntrada = document.getElementById("entrada");
const cajaResultado = document.getElementById("resultado");
const textoEstado = document.getElementById("estado-texto");
const cajaEstado = document.getElementById("estado");
const barraContenedor = document.getElementById("progreso");
const barra = document.getElementById("progreso-barra");
const insigniaBackend = document.getElementById("backend");

// Datos de cada dirección de traducción
const idiomas = {
  "en-es": {
    modelo: "Xenova/opus-mt-en-es",
    boton: "EN → ES",
    origen: "Inglés",
    destino: "Español",
    etiquetaEntrada: "Texto en inglés",
    etiquetaResultado: "Traducción al español",
    placeholder: "Write the text you want to translate...",
  },
  "es-en": {
    modelo: "Xenova/opus-mt-es-en",
    boton: "ES → EN",
    origen: "Español",
    destino: "Inglés",
    etiquetaEntrada: "Texto en español",
    etiquetaResultado: "Traducción al inglés",
    placeholder: "Escribe el texto que quieres traducir...",
  },
};

let direccion = "en-es";

// Aquí guardo los modelos que ya he cargado para no cargarlos otra vez
let modelosCargados = {};

// "webgpu" o "wasm", se decide al arrancar
let dispositivo = "wasm";

// Comprueba si el navegador puede usar WebGPU
async function hayWebGPU() {
  // Primero miro si existe la API
  if (!("gpu" in navigator)) {
    return false;
  }
  // Y luego si hay una tarjeta gráfica que se pueda usar
  try {
    const adaptador = await navigator.gpu.requestAdapter();
    if (adaptador) {
      return true;
    }
    return false;
  } catch (error) {
    return false;
  }
}

// Muestra un mensaje en el estado
function ponerEstado(mensaje, tipo) {
  textoEstado.textContent = mensaje;
  cajaEstado.className = "estado";
  if (tipo) {
    cajaEstado.classList.add(tipo);
  }
  barraContenedor.hidden = true;
}

// Muestra el porcentaje de carga del modelo
function ponerProgreso(porcentaje) {
  textoEstado.textContent = "Cargando modelo... " + porcentaje + "%";
  cajaEstado.className = "estado";
  barraContenedor.hidden = false;
  barra.style.width = porcentaje + "%";
}

function ponerBackend() {
  if (dispositivo === "webgpu") {
    insigniaBackend.textContent = "Backend: WebGPU";
  } else {
    insigniaBackend.textContent = "Backend: WASM";
  }
}

// Activa o desactiva los botones
function bloquearBotones(bloquear) {
  botonTraducir.disabled = bloquear;
  botonCambiar.disabled = bloquear;
  botonCopiar.disabled = bloquear || cajaResultado.textContent === "";
}

// Carga el modelo de la dirección actual (o lo coge de los ya cargados)
async function cargarModelo() {
  if (modelosCargados[direccion]) {
    return modelosCargados[direccion];
  }

  // Un modelo tiene varios archivos, así que sumo el progreso de todos
  const archivos = {};

  function alProgresar(datos) {
    if (datos.status === "progress" && datos.total) {
      archivos[datos.file] = { cargado: datos.loaded, total: datos.total };

      let cargado = 0;
      let total = 0;
      for (const nombre in archivos) {
        cargado += archivos[nombre].cargado;
        total += archivos[nombre].total;
      }
      ponerProgreso(Math.round((cargado / total) * 100));
    }
  }

  // En WebGPU uso el modelo completo y en WASM el cuantizado (más ligero)
  let tipoDatos = "q8";
  if (dispositivo === "webgpu") {
    tipoDatos = "fp32";
  }

  ponerProgreso(0);
  const traductor = await pipeline("translation", idiomas[direccion].modelo, {
    device: dispositivo,
    dtype: tipoDatos,
    progress_callback: alProgresar,
    session_options: { logSeverityLevel: 3 }, // para que onnxruntime no llene la consola de avisos
  });

  modelosCargados[direccion] = traductor;
  return traductor;
}

// Carga el modelo y traduce el texto
async function traducirConModelo(texto) {
  const traductor = await cargarModelo();
  ponerEstado("Traduciendo...");

  // Traduzco cada línea por separado para que no se pierdan párrafos
  const lineas = texto.split("\n");
  for (let i = 0; i < lineas.length; i++) {
    if (lineas[i].trim() !== "") {
      const salida = await traductor(lineas[i]);
      lineas[i] = salida[0].translation_text;
    }
  }
  return lineas.join("\n");
}

// Botón Traducir
async function traducir() {
  const texto = textoEntrada.value.trim();
  if (texto === "") {
    ponerEstado("Escribe un texto para traducir.", "error");
    return;
  }

  bloquearBotones(true);

  try {
    let resultado;
    try {
      resultado = await traducirConModelo(texto);
    } catch (error) {
      // Si falla con WebGPU, cambio a WASM y lo intento otra vez
      if (dispositivo === "webgpu") {
        console.warn("WebGPU ha fallado, cambiando a WASM:", error);
        dispositivo = "wasm";
        modelosCargados = {}; // los modelos de WebGPU ya no sirven
        ponerBackend();
        resultado = await traducirConModelo(texto);
      } else {
        throw error;
      }
    }

    cajaResultado.textContent = resultado;
    ponerEstado("Listo", "ok");
  } catch (error) {
    console.error("Error al traducir:", error);
    ponerEstado("Error: no se ha podido traducir. Revisa tu conexión e inténtalo de nuevo.", "error");
  }

  bloquearBotones(false);
}

// Cambia los textos de la página según la dirección
function actualizarTextos() {
  const datos = idiomas[direccion];
  document.getElementById("texto-direccion").textContent = datos.boton;
  document.getElementById("idioma-origen").textContent = datos.origen;
  document.getElementById("idioma-destino").textContent = datos.destino;
  document.getElementById("etiqueta-entrada").textContent = datos.etiquetaEntrada;
  document.getElementById("etiqueta-resultado").textContent = datos.etiquetaResultado;
  textoEntrada.placeholder = datos.placeholder;
}

// Botón de cambiar idioma
function cambiarDireccion() {
  if (direccion === "en-es") {
    direccion = "es-en";
  } else {
    direccion = "en-es";
  }
  cajaResultado.textContent = "";
  actualizarTextos();
  bloquearBotones(false);
  ponerEstado("Listo");
}

// Botón Copiar
async function copiar() {
  try {
    await navigator.clipboard.writeText(cajaResultado.textContent);
    botonCopiar.textContent = "¡Copiado!";
  } catch (error) {
    botonCopiar.textContent = "No se pudo copiar";
  }
  setTimeout(function () {
    botonCopiar.textContent = "Copiar";
  }, 1500);
}

// Al cargar la página
async function iniciar() {
  botonTraducir.addEventListener("click", traducir);
  botonCambiar.addEventListener("click", cambiarDireccion);
  botonCopiar.addEventListener("click", copiar);

  actualizarTextos();

  if (await hayWebGPU()) {
    dispositivo = "webgpu";
  }
  ponerBackend();
  ponerEstado("Listo. El modelo se descargará la primera vez que traduzcas.");
}

iniciar();
