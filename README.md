# EPP Guard · Motor combinado

Aplicación web para detección local de equipos de protección personal. La versión
20.2 integra dos detectores en una sola lista de resultados:

- BuildVision v0.3: cascos y chalecos de seguridad.
- YOLO11s propio, Dataset 17: personas, gafas de seguridad, guantes, botas,
  gafas comunes y zapatos comunes.

La selección es fija por clase, a partir del piloto de evaluación. No se compara
la confianza bruta entre modelos para escoger un ganador por imagen. Los informes
conservan el modelo de origen y la huella SHA-256 de cada detección.

## Uso

Abra https://alexorozcovision001.github.io/DeteccionEpp/ en Edge o Chrome,
configure el administrador y pulse **Cargar modelo** o **Iniciar monitoreo**.
La aplicación mantiene ambos modelos cargados y analiza el mismo fotograma con
los dos. Use **Banco de imágenes** para procesar lotes y exportar el ZIP.

Entrada fija: 640 × 640, RGB normalizado. Confianza inicial: 0,35. IoU NMS: 0,35.
YOLO11s conserva la preparación con relleno negro y redimensionado anterior.
BuildVision utiliza relleno gris 114 y dimensiones enteras. Se reutilizan los
buffers, con dos preparaciones y dos inferencias secuenciales. WebGPU es la
primera opción; se intenta WASM si no carga el motor completo. Los FPS visuales
de cámara y las inferencias por segundo son medidas diferentes.

## Descarga y privacidad

La versión de GitHub Pages carga ONNX Runtime Web 1.27.0 desde jsDelivr, con
integridad SRI del JavaScript, y BuildVision desde una revisión fija del autor
en Hugging Face. YOLO11s permanece en este repositorio. Se verifica el SHA-256
de ambos pesos antes de crear las sesiones y se conservan en caché si el
navegador lo permite. Se necesita Internet para obtener los recursos que
todavía no estén disponibles en caché. Los recursos WebAssembly también se
obtienen de la misma versión fija del runtime.

Las imágenes y el video se procesan en el dispositivo. El procesamiento del
banco no envía imágenes a GitHub, Hugging Face, jsDelivr ni ThingSpeak. Los
envíos opcionales de evidencias e IoT requieren configuración en la aplicación.

## Comparación

El enlace al final de la aplicación abre `comparacion.html`. Permite medir
distintas preparaciones con los mismos pesos y umbrales, o sólo el motor final.
Exporta tiempos y cajas. TP, FP y FN requieren referencias anotadas y revisadas.

En el banco de desarrollo de 86 fotos y 153 revisiones de clase, el motor
combinado obtuvo 93 TP, 24 FP y 144 FN: precisión 79,49 %, sensibilidad 39,24 %
y F1 52,54 %. La aplicación original obtuvo un F1 de 36,16 %. El tiempo medio
en el navegador ensayado pasó de 260,1 a 536,4 ms por imagen. Esta selección y
su preparación se ajustaron con el banco conocido. Falta validación independiente
con imágenes nuevas y continuidad en video real. No se demuestra confiabilidad
general ni mayor velocidad.

## Desarrollo

Para una prueba local, sirva la carpeta por HTTP y abra localhost. La cámara
fuera de localhost requiere HTTPS. GitHub Pages proporciona HTTPS. Pages no
añade las cabeceras COOP/COEP del servidor local utilizado en el piloto, por lo
que el respaldo WASM puede utilizar un solo hilo. La velocidad debe medirse
en el navegador y dispositivo de destino.

Pruebas: `node --test tests/selector.test.mjs tests/image-bank.test.mjs`.
El historial, modelos anteriores, scripts de exportación y documentos de
evaluación permanecen disponibles. Los modelos anteriores no son componentes
activos del motor combinado.

## Fuentes

Pesos propios: YOLO11s entrenado con Dataset 17. Modelo complementario:
https://huggingface.co/constructelligence/construction-site-safety-hazards

Runtime: https://github.com/microsoft/onnxruntime

Los avisos y las huellas de los componentes se conservan en `licenses/` y
`models/selector_epp/metadata.json`.
