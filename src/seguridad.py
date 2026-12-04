"""
seguridad.py - parte de seguridad: leer el código de 4 dígitos con las tarjetas Morse.

Cada tarjeta tiene 5 símbolos negros (punto = círculo, raya = rectángulo). Solo
miramos lo que hay dentro del recuadro blanco del centro: lo pasamos a gris, lo
suavizamos, umbralizamos (lo negro pasa a blanco), hacemos una apertura para quitar
ruido y sacamos las componentes conexas. Cada componente es un símbolo y según lo
ancho que sea respecto a lo alto decidimos si es punto o raya.

Un dígito solo cuenta si se lee igual 15 fotogramas seguidos, y hay que quitar la
tarjeta antes de enseñar la siguiente. Con 4 dígitos se compara con SECRET.

Se puede probar suelto, sin el resto del programa:
    cd src
    python seguridad.py
Teclas: b = borrar lo que llevas, s = guardar las imágenes de cada paso
(en pasos_seguridad/), q / ESC = salir.
"""

import os
import time
import cv2
import numpy as np

# --- parámetros ---
CAMERA_INDEX = 0
WIDTH, HEIGHT = 1280, 720
SECRET = (1, 9, 0, 5) # contraseña S* -- A CAMBIAR --

GUIDE_W, GUIDE_H = 560, 260 # recuadro guía (px) donde se pone la tarjeta
BLUR_SIGMA = 1.5 # sigma del filtro gaussiano
THRESH = 100 # umbral fijo: píxel < THRESH -> símbolo (ajustar con la luz de la sala)
OPEN_K = 5 # tamaño del kernel de la apertura
MIN_AREA = 150 # área mínima (px) de una componente para ser símbolo
DOT_MAX_R = 1.4 # r = w/h <= DOT_MAX_R -> punto
DASH_MIN_R = 1.8 # r = w/h >= DASH_MIN_R -> raya (entre ambos: lectura dudosa)

N_STABLE = 15 # fotogramas seguidos con la misma lectura para aceptar un dígito
N_EMPTY = 10 # fotogramas sin símbolos para considerar que la tarjeta ha salido
T_RESET = 20.0 # segundos sin actividad que borran la secuencia a medias
T_WRONG_WAIT = 4.0 # segundos de espera tras un código erróneo antes de leer otra tarjeta

MORSE = {
    ".----": 1, "..---": 2, "...--": 3, "....-": 4, ".....": 5,
    "-....": 6, "--...": 7, "---..": 8, "----.": 9, "-----": 0,
}


# --- detector de símbolos ---
def guide_box(frame):
    """
    Recuadro del centro donde hay que poner la tarjeta.

    Entrada: frame (imagen de la cámara)
    Salida: (x, y, w, h) del recuadro
    """
    H_img, W_img = frame.shape[:2]
    x = (W_img - GUIDE_W) // 2
    y = (H_img - GUIDE_H) // 2
    return x, y, GUIDE_W, GUIDE_H


def detect_symbols(roi_bgr):
    """
    Busca los símbolos dentro del recuadro. Devuelve la lectura ('.' y '-', o None si no
    hay 5 símbolos claros), los símbolos con su rectángulo y las imágenes de cada paso.

    Entrada: roi_bgr (lo que hay dentro del recuadro, en BGR)
    Salida: (reading, symbols, steps): la lectura o None, los símbolos (x, y, w, h,
        tipo) y las imágenes de cada paso
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), BLUR_SIGMA)
    # umbral fijo invertido: los símbolos negros quedan en blanco (255)
    _, binary = cv2.threshold(blur, THRESH, 255, cv2.THRESH_BINARY_INV)
    # apertura (erosión + dilatación): elimina puntos sueltos sin deformar los símbolos
    kernel = np.ones((OPEN_K, OPEN_K), np.uint8)
    opened = cv2.dilate(cv2.erode(binary, kernel), kernel)

    # componentes conexas con un área mínima y su rectángulo mínimo
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    comps = []
    for i in range(1, n): # la 0 es el fondo
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        # se descartan componentes que tocan el borde del recuadro (p.ej. dedos, borde de la tarjeta)
        if x == 0 or y == 0 or x + w >= opened.shape[1] or y + h >= opened.shape[0]:
            continue
        comps.append((x, y, w, h))

    symbols = []
    reading = None
    if comps:
        # los símbolos de una tarjeta están en la misma fila y miden lo mismo de alto
        # (ajustamos una recta a los centros para aceptar tarjetas un poco torcidas)
        h_med = np.median([c[3] for c in comps])
        row = [c for c in comps if 0.5 * h_med <= c[3] <= 2.0 * h_med]
        if len(row) >= 2:
            cxs = np.array([c[0] + c[2] / 2 for c in row])
            cys = np.array([c[1] + c[3] / 2 for c in row])
            a, b = np.polyfit(cxs, cys, 1)
            row = [c for c, cx, cy in zip(row, cxs, cys) if abs(cy - (a * cx + b)) <= 0.5 * h_med]
        row.sort(key=lambda c: c[0] + c[2] / 2) # izquierda -> derecha por c_x

        chars = []
        for (x, y, w, h) in row:
            r = w / h
            if r <= DOT_MAX_R:
                t = "."
            elif r >= DASH_MIN_R:
                t = "-"
            else:
                t = "?" # dudoso
            symbols.append((x, y, w, h, t))
            chars.append(t)
        code = "".join(chars)
        if len(code) == 5 and "?" not in code:
            reading = code

    # imagen con las componentes coloreadas
    comp_vis = cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h, t) in symbols:
        color = (0, 200, 0) if t == "." else (0, 0, 255) if t == "-" else (0, 200, 255)
        cv2.rectangle(comp_vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(comp_vis, t, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    steps = {"1_gris": gray, "2_gaussiano": blur, "3_umbral": binary,
             "4_apertura": opened, "5_componentes": comp_vis}
    return reading, symbols, steps


# --- decodificador ---
class MorseDecoder:
    """Va guardando los dígitos (hasta 4) y al final dice si el código es correcto o no."""

    def __init__(self, secret=SECRET):
        self.secret = tuple(secret)
        self.blocked_until = 0.0 # tras un código erróneo no se lee nada hasta este instante
        self.reset()

    def reset(self):
        self.sequence = [] # S = (d1, d2, d3, d4)
        self.candidate = None
        self.count = 0
        self.waiting_removal = False
        self.empty_count = 0
        self.last_activity = time.time()

    def update(self, reading, n_symbols):
        """
        Se llama en cada fotograma con la lectura actual. Devuelve lo que ha pasado:
        None, 'digit', 'correct', 'wrong' o 'expired'.

        Entrada: reading (lectura de 5 símbolos o None), n_symbols (símbolos vistos)
        Salida: None, 'digit', 'correct', 'wrong' o 'expired'
        """
        # tras un código erróneo: espera de T_WRONG_WAIT s (y que se retire la tarjeta)
        if time.time() < self.blocked_until:
            return None

        # secuencia a medias sin actividad durante T_RESET -> se olvida
        if self.sequence and time.time() - self.last_activity > T_RESET:
            self.reset()
            return "expired"

        # tras aceptar un dígito, esperar a que la tarjeta salga (evita contarla dos veces)
        if self.waiting_removal:
            self.empty_count = self.empty_count + 1 if n_symbols == 0 else 0
            if self.empty_count >= N_EMPTY:
                self.waiting_removal = False
            return None

        digit = MORSE.get(reading) if reading else None
        if digit is None:
            self.candidate, self.count = None, 0
            return None

        # misma lectura N_STABLE fotogramas seguidos -> dígito aceptado
        if digit == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = digit, 1
        if self.count < N_STABLE:
            return None

        self.sequence.append(digit)
        self.candidate, self.count = None, 0
        self.waiting_removal, self.empty_count = True, 0
        self.last_activity = time.time()

        if len(self.sequence) < 4:
            return "digit"
        ok = tuple(self.sequence) == self.secret # el código es correcto si coincide
        self.reset()
        if not ok:
            self.blocked_until = time.time() + T_WRONG_WAIT
            self.waiting_removal = True # además hay que retirar la última tarjeta
        return "correct" if ok else "wrong"

    def wait_left(self):
        """
        Segundos que faltan para poder volver a intentarlo después de un código erróneo.

        Entrada: nada
        Salida: segundos que quedan de espera (0 si no hay)
        """
        return max(0.0, self.blocked_until - time.time())

    def progress(self):
        return len(self.sequence), (self.count / N_STABLE if self.candidate is not None else 0.0)


# --- bucle del bloqueo ---
def run_security(cap, map1=None, map2=None, on_event=None):
    """
    Bucle de la parte de seguridad. Devuelve True si se mete bien el código y False si
    se sale con q/ESC. on_event sirve para que main.py diga los avisos por voz.

    Entrada: cap (cámara abierta), map1, map2 (mapas de remap o None), on_event (función
        para los eventos, opcional)
    Salida: True si el código es correcto, False si se sale con q / ESC
    """
    decoder = MorseDecoder()
    message, message_until = "", 0.0
    t_prev, fps = time.time(), 0.0
    os.makedirs("pasos_seguridad", exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            return False
        if map1 is not None:
            frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)

        gx, gy, gw, gh = guide_box(frame)
        roi = frame[gy:gy + gh, gx:gx + gw]
        reading, symbols, steps = detect_symbols(roi)
        event = decoder.update(reading, len(symbols))

        if event == "digit":
            message = f"Digito {len(decoder.sequence)} leido. Retire la tarjeta."
        elif event == "wrong":
            message = "CODIGO ERRONEO"
        elif event == "expired":
            message = "Secuencia borrada por inactividad"
        elif event == "correct":
            message = "ACCESO CONCEDIDO"
        if event:
            message_until = time.time() + (T_WRONG_WAIT if event == "wrong" else 2.0)
            if on_event:
                on_event(event)

        # --- dibujo ---
        view = frame.copy()
        cv2.rectangle(view, (gx, gy), (gx + gw, gy + gh), (255, 255, 255), 2)
        cv2.putText(view, "Coloque la tarjeta aqui", (gx, gy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for (x, y, w, h, t) in symbols:
            color = (0, 200, 0) if t == "." else (0, 0, 255) if t == "-" else (0, 200, 255)
            cv2.rectangle(view, (gx + x, gy + y), (gx + x + w, gy + y + h), color, 2)
        n_done, frac = decoder.progress()
        stars = " ".join(["*"] * n_done + ["_"] * (4 - n_done))
        cv2.putText(view, f"Codigo: {stars}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
        cv2.putText(view, "b = borrar codigo    q = salir", (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if frac > 0: # barra de progreso de la lectura estable
            bar_end = gx + int(gw * min(frac, 1))
            cv2.rectangle(view, (gx, gy + gh + 10), (bar_end, gy + gh + 22), (0, 255, 0), -1)
        if decoder.wait_left() > 0:
            cv2.putText(view, f"Espere {decoder.wait_left():.0f} s para volver a intentarlo",
                        (gx, gy + gh + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif decoder.waiting_removal:
            cv2.putText(view, "Retire la tarjeta", (gx, gy + gh + 50), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
        if time.time() < message_until:
            color = (0, 0, 255) if message == "CODIGO ERRONEO" else (0, 255, 0)
            cv2.putText(view, message, (20, HEIGHT - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        t_now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        cv2.putText(view, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Bloqueo", view)

        if event == "correct":
            cv2.waitKey(1000)
            cv2.destroyWindow("Bloqueo")
            return True

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            cv2.destroyWindow("Bloqueo")
            return False
        if key == ord('b'):
            decoder.reset()
            message, message_until = "Secuencia borrada", time.time() + 2.0
        if key == ord('s'):
            stamp = time.strftime("%H%M%S")
            cv2.imwrite(f"pasos_seguridad/{stamp}_0_original.png", roi)
            for name, img in steps.items():
                cv2.imwrite(f"pasos_seguridad/{stamp}_{name}.png", img)
            message, message_until = "Pasos guardados en pasos_seguridad/", time.time() + 2.0


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        print(f"No se puede abrir la cámara (índice {CAMERA_INDEX}).")
        return
    try:
        from tracker import load_undistort_maps # misma corrección que el resto del proyecto
        map1, map2 = load_undistort_maps()
    except (ImportError, FileNotFoundError):
        print("Aviso: sin calibracion.npz, se trabaja sin corregir la distorsión.")
        map1 = map2 = None

    ok = run_security(cap, map1, map2, on_event=lambda e: print("Evento:", e))
    print("Acceso concedido" if ok else "Salida sin acceso")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
