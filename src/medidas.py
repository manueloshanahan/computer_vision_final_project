"""
medidas.py - cálculos de la postura y de la distancia a la pantalla.

- Ángulos: con los centros de las pegatinas sacamos el ángulo del cuello
  (theta_CV, entre E y C) y la inclinación del tronco (theta_T, entre C y H).
- Borde de la pantalla: Canny + HoughLinesP dentro de la región del ordenador,
  nos quedamos con las líneas largas y casi verticales más cercanas a la persona.
- Escala: medimos el ancho en píxeles del post-it (sabemos que mide W_REF_CM),
  y así pasamos la distancia oreja-pantalla de píxeles a cm (restando lo que hay
  de la oreja al ojo).

No se ejecuta solo, lo usa main.py.
"""

import math
import cv2
import numpy as np

W_REF_CM =7.5 # ancho real de la pegatina de escala (MEDIDLO con regla) -- CAMBIAR --
EYE_OFFSET_CM = 8.0 # distancia aprox. de la oreja al ojo (se resta para tener la distancia ojo-pantalla)
S_MIN = 60 # saturación mínima para considerar que un píxel es de la pegatina
CANNY_LOW, CANNY_HIGH = 50, 150
HOUGH_THRESHOLD = 40 # votos mínimos en el acumulador
MIN_LINE_FRAC = 0.4 # longitud mínima del segmento, como fracción de la altura del ROI
MAX_GAP = 10
MAX_TILT_DEG = 60 # ángulo máximo respecto a la vertical (la tapa puede estar inclinada)
LONG_FRAC = 0.7 # solo las líneas de al menos el 70 % de la más larga


# --- ángulos ---
def posture_angles(E, C, H):
    """
    Ángulos de cuello y tronco (en grados) a partir de los centros de E, C y H.

    Entrada: E, C, H (centros (x, y) de las pegatinas, en píxeles)
    Salida: (theta_cv, theta_t) en grados
    """
    xE, yE = E
    xC, yC = C
    xH, yH = H
    theta_cv = math.degrees(math.atan2(abs(yE - yC), abs(xE - xC)))
    theta_t = math.degrees(math.atan2(abs(xC - xH), abs(yC - yH)))
    return theta_cv, theta_t


# --- borde de la pantalla ---
def detect_screen_edge(frame_bgr, pc_roi, person_x):
    """
    Busca con Canny + HoughLinesP el borde de la pantalla dentro de la región del
    ordenador: una línea larga, casi vertical y lo más cerca posible de la persona.
    Devuelve esa línea (o None) y la imagen de Canny.

    Entrada: frame_bgr (foto), pc_roi (región del ordenador), person_x (x de la pegatina
        E)
    Salida: (línea, edges): la línea (x1, y1, x2, y2) o None, y la imagen de Canny
    """
    x, y, w, h = pc_roi
    roi = frame_bgr[y:y + h, x:x + w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, HOUGH_THRESHOLD,
                            minLineLength=int(MIN_LINE_FRAC * h), maxLineGap=MAX_GAP)
    if lines is None:
        return None, edges

    # nos quedamos con las líneas largas y poco inclinadas, y de ellas la más cercana a la persona
    cands = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        tilt = math.degrees(math.atan2(abs(x2 - x1), abs(y2 - y1))) # 0 = vertical
        if tilt > MAX_TILT_DEG:
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        cands.append((length, (x1 + x, y1 + y, x2 + x, y2 + y))) # a coordenadas de imagen
    if not cands:
        return None, edges
    max_len = max(c[0] for c in cands)
    long_ones = [seg for length, seg in cands if length >= LONG_FRAC * max_len]
    best = min(long_ones, key=lambda seg: abs((seg[0] + seg[2]) / 2 - person_x))
    return best, edges


def screen_edge_candidates(frame_bgr, pc_roi, person_x, max_n=8):
    """
    Líneas que pueden ser el borde: primero la que elegiría detect_screen_edge y luego
    el resto de más larga a más corta (para poder cambiarla con n).

    Entrada: frame_bgr (foto), pc_roi (región del ordenador), person_x (x de E), max_n
        (máximo de líneas)
    Salida: (lista de líneas, edges)
    """
    best, edges = detect_screen_edge(frame_bgr, pc_roi, person_x)
    if best is None:
        return [], edges
    x, y, w, h = pc_roi
    gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lines = cv2.HoughLinesP(cv2.Canny(gray, CANNY_LOW, CANNY_HIGH), 1, np.pi / 180, HOUGH_THRESHOLD,
                            minLineLength=int(MIN_LINE_FRAC * h), maxLineGap=MAX_GAP)
    others = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if math.degrees(math.atan2(abs(x2 - x1), abs(y2 - y1))) > MAX_TILT_DEG:
            continue
        seg = (x1 + x, y1 + y, x2 + x, y2 + y)
        if tuple(int(v) for v in seg) != tuple(int(v) for v in best):
            others.append((math.hypot(x2 - x1, y2 - y1), seg))
    others.sort(key=lambda c: -c[0])
    return [best] + [seg for _, seg in others[:max_n - 1]], edges


# --- escala ---
def measure_scale(frame_bgr, ref_roi, w_ref_cm=W_REF_CM):
    """
    Mide el ancho en píxeles del post-it. Devuelve la escala en cm por píxel (o None si
    no lo encuentra), la máscara y el rectángulo medido.

    Entrada: frame_bgr (foto), ref_roi (región del post-it), w_ref_cm (ancho real del
        post-it en cm)
    Salida: (escala en cm/px o None, máscara, rectángulo medido o None)
    """
    x, y, w, h = ref_roi
    hsv = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, S_MIN, 0), (180, 255, 255)) # umbral de saturación
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(cv2.erode(mask, kernel), kernel) # apertura
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None, mask, None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) # la componente más grande
    bx, by, w_ref_px, h_ref_px = (int(v) for v in stats[i, :4])
    if w_ref_px < 5:
        return None, mask, None
    box = (x + bx, y + by, w_ref_px, h_ref_px) # en coordenadas de la imagen
    return w_ref_cm / w_ref_px, mask, box


def closest_point(segment, P):
    """
    Punto del borde de la pantalla que queda más cerca de P.

    Entrada: segment (x1, y1, x2, y2), P (punto (x, y))
    Salida: (x, y) del punto del segmento más cercano a P
    """
    x1, y1, x2, y2 = (float(v) for v in segment)
    vx, vy = x2 - x1, y2 - y1
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else ((P[0] - x1) * vx + (P[1] - y1) * vy) / L2
    t = min(max(t, 0.0), 1.0)
    return x1 + t * vx, y1 + t * vy


def pixel_distance(E, segment):
    """
    Distancia en píxeles de E al borde de la pantalla.

    Entrada: E (centro de la oreja), segment (borde de la pantalla)
    Salida: distancia en píxeles
    """
    qx, qy = closest_point(segment, E)
    return math.hypot(E[0] - qx, E[1] - qy)


def distance_cm(E, screen_segment, scale, eye_offset=EYE_OFFSET_CM):
    """
    Distancia ojo-pantalla en cm: los píxeles por la escala, menos lo que hay de la
    oreja al ojo.

    Entrada: E, screen_segment (borde de la pantalla), scale (cm/px), eye_offset (cm de
        oreja a ojo)
    Salida: distancia ojo-pantalla en cm, o None si falta el borde o la escala
    """
    if screen_segment is None or scale is None:
        return None
    return max(scale * pixel_distance(E, screen_segment) - eye_offset, 0.0)