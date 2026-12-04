# MorsePosture: monitor de postura y distancia

Proyecto final de **Visión por Ordenador I** (3.º de Ingeniería Matemática, Universidad Pontificia Comillas ICAI, curso 2026/27).

**Autores:** Manuel O'Shanahan Delgado-Taramona y Lucía Raventós Gonzalvo (3.º IMAT B).

Sistema de visión por ordenador  que vigila, con una webcam colocada de lado, la **postura** (cuello y espalda) y la **distancia a la pantalla** de una persona sentada frente al ordenador, y le avisa por voz cuando debe corregirlas. El acceso está protegido por un **código de cuatro dígitos en Morse** que se enseña a la cámara con tarjetas impresas.

---

## Funcionamiento

![Diagrama de bloques](docs/diagrama_bloques.png)

La cámara se calibra una vez, offline. Después, el programa pasa por tres fases dentro de un único bucle de vídeo, y cada fotograma se corrige primero de distorsión con `remap`:

1. **Bloqueo.** El usuario enseña cuatro tarjetas Morse dentro del recuadro guía. Si el código es correcto, se pasa a la selección; si no, se anuncia «código erróneo» y se borra la secuencia.
2. **Selección.** Con la persona de perfil se toma una foto y se marcan las tres pegatinas (E oreja, C base del cuello, H cadera), la región del ordenador y la pegatina de escala.
3. **Vigilancia.** Se siguen las pegatinas en tiempo real, se calculan los ángulos de cuello (θ_CV) y tronco (θ_T) y la distancia ojo-pantalla, y se avisa por voz: «endereza la espalda», «posiciona tu cuello recto», «aléjate» o «acércate».

Al salir se muestra un informe de la sesión con el porcentaje de tiempo con buena postura y la gráfica de los ángulos.

---

## Módulos

| Módulo | Archivo | Técnicas principales |
|---|---|---|
| Calibración (offline) | `src/CALIBRAR_lab2.ipynb` | `findChessboardCorners`, `cornerSubPix`, `calibrateCamera` (con k₃ = 0) |
| Seguridad (código Morse) | `src/seguridad.py` | gris, gaussiano, `threshold`, apertura (`erode` + `dilate`), `connectedComponentsWithStats`, relación de aspecto |
| Tracker | `src/tracker.py` | histograma de tono, `calcBackProject`, `meanShift`, filtro de Kalman por pegatina |
| Medidas | `src/medidas.py` | ángulos θ_CV y θ_T, `Canny` + `HoughLinesP` para el borde de la pantalla, escala con `inRange` |
| Avisos por voz | `src/avisos.py` | persistencia de 5 s, 15 s entre avisos, histéresis, voz de Windows (SAPI) en un hilo aparte |
| Programa principal | `src/main.py` | bucle de vídeo, fases, salida de vídeo con FPS e informe final |

### Calibración

17 fotografías de un tablero de ajedrez (10 × 7 esquinas interiores) a 1920 × 1080, en `data/calibracion/`. Los parámetros se guardan en `src/calibracion.npz` y se escalan a 1280 × 720 (×2/3) al arrancar el programa.

| Parámetro | Valor (1920 × 1080) |
|---|---|
| f_x, f_y | 1346,43 · 1350,06 px |
| c_x, c_y | 953,32 · 512,84 px |
| d = (k₁, k₂, p₁, p₂, k₃) | (0,174, −0,396, −0,002, −0,005, 0) |
| Error RMS de reproyección | 0,44 px |

---

## Instalación

Requiere Python 3 en Windows (la voz usa la síntesis de Windows) y una webcam.

```bash
git clone https://github.com/manueloshanahan/computer_vision_final_project.git
cd computer_vision_final_project
pip install -r requirements.txt
```

## Materiales

- **Tarjetas Morse:** `materiales/tarjetas_morse_6.pdf`. Son 6 tarjetas A4 apaisadas; al girar una 180° se lee otro dígito (1 ↔ 9, 2 ↔ 8, 3 ↔ 7, 4 ↔ 6; el 5 y el 0 son simétricos). Imprimir a tamaño real en papel mate.
- **Pegatinas:** `materiales/estrellas_3.pdf` (verde para E, cian para C y azul para H).
- **Pegatina de escala:** un post-it de color pegado en el portátil. Su ancho real se indica en `W_REF_CM` (`src/medidas.py`, 7,5 cm por defecto).

---

## Uso

Ejecutar siempre desde la carpeta `src`:

```bash
cd src
python main.py
```

1. **Bloqueo:** enseñar las 4 tarjetas, una a una, dentro del recuadro blanco, retirando cada tarjeta antes de enseñar la siguiente. La contraseña de ejemplo es **1905** (`SECRET` en `src/seguridad.py`).
2. **Foto:** colocarse de perfil y pulsar **ESPACIO**.
3. **Selección:** marcar con el ratón E, C, H, el ordenador y la pegatina de escala, pulsando **ENTER** tras cada una.
4. **Borde de la pantalla:** **n** pasa a la siguiente línea candidata y **ENTER** la acepta.
5. **Vigilancia:** sentarse recto y pulsar **p** para guardar la postura de referencia.

| Tecla | Fase | Acción |
|---|---|---|
| `b` | Bloqueo | Borrar los dígitos introducidos |
| `s` | Bloqueo | Guardar las imágenes de cada paso en `pasos_seguridad/` |
| `p` | Vigilancia | Guardar la postura actual como correcta |
| `m` | Vigilancia | Calibrar la distancia sentándose a 60 cm (medidos con metro) |
| `r` | Vigilancia | Repetir la selección de pegatinas |
| `l` (ele) | Vigilancia | Bloquear de nuevo y pedir el código |
| `q` / `Esc` | Bloqueo, foto y vigilancia | Salir (desde la vigilancia, muestra además el informe de la sesión) |

Si la cámara no se abre, cambiar `CAMERA_INDEX` en `src/tracker.py` y `src/seguridad.py` (0 suele ser la webcam integrada). Para probar solo la cámara: `python test.py`.

---

## Estructura del repositorio

```text
.
├── data/calibracion/        # Fotos del tablero para la calibración
├── docs/                    # Diagrama de bloques
├── materiales/              # Tarjetas Morse y pegatinas para imprimir
├── src/
│   ├── CALIBRAR_lab2.ipynb  # Calibración offline (genera calibracion.npz)
│   ├── calibracion.npz      # K, d y RMS
│   ├── main.py              # Programa principal
│   ├── seguridad.py         # Detector Morse y decodificador
│   ├── tracker.py           # meanShift + Kalman por pegatina
│   ├── medidas.py           # Ángulos, borde de la pantalla y escala
│   ├── avisos.py            # Reglas de aviso y voz
│   └── test.py              # Prueba de la cámara
|
└── requirements.txt
```

---

## Resultados

| Prueba | Resultado |
|---|---|
| FPS medios en bloqueo | 29,7 |
| FPS medios en vigilancia | 30,9 |
| Lecturas correctas de tarjetas | 100 % |
| Error de la distancia frente al metro | 5 % |

En una sesión de prueba de 2,3 minutos, alternando posturas correctas e incorrectas, el sistema registró un 37 % del tiempo con buena postura y detectó claramente un encorvamiento deliberado (θ_CV bajó de ~88° a ~35° y θ_T subió de ~6° a ~30°).

## Futuros desarrollos

- Encender la cámara solo una fracción del tiempo para ahorrar energía.
- Umbral adaptativo en el detector Morse para no depender de la iluminación.
- Escala a partir de la calibración y la distancia cámara-persona, sin pegatina.
- Medir también la altura y la inclinación de la pantalla con las líneas de Hough.

---

Para el desarrollo se ha utilizado Claude (Anthropic) como asistente de apoyo, tal y como se detalla en el informe.
