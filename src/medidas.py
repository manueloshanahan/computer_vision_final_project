"""
Medidas de postura y distancia.

- Ángulos con los centros de las pegatinas E (oreja), C (cuello C7) y H (cadera):
      theta_CV = arctan(|yE - yC| / |xE - xC|)     (ángulo craneovertebral)
      theta_T  = arctan(|xC - xH| / |yC - yH|)     (inclinación del tronco)
- Borde de la pantalla: Canny + HoughLinesP (Tema 4, Sesión 4 B) dentro del ROI fijo del
  ordenador. Se calcula una vez al seleccionar, porque el portátil no se mueve.
- Escala: pegatina de color de tamaño conocido en el portátil. Su ancho en píxeles se
  mide con una umbralización de la saturación + componentes conexas.
      s = W_ref / w_ref,   d = s * d_px - offset,   d_px = ||E - Q|| (Q = punto de la pantalla más cercano a E)
  (offset = separación oreja-ojo, para que d sea la distancia ojo-pantalla)
"""

import math
import cv2
import numpy as np

W_REF_CM =7.5            # ancho real de la pegatina de escala (MEDIDLO con regla)
EYE_OFFSET_CM = 8.0       # distancia horizontal aproximada entre la oreja (E) y el ojo; se resta para
                          # obtener la distancia ojo-pantalla, que es la que dan las recomendaciones
S_MIN = 60                # saturación mínima para considerar que un píxel es de la pegatina
CANNY_LOW, CANNY_HIGH = 50, 150
HOUGH_THRESHOLD = 40      # votos mínimos en el acumulador
MIN_LINE_FRAC = 0.4       # longitud mínima del segmento, como fracción de la altura del ROI
MAX_GAP = 10
MAX_TILT_DEG = 60         # la tapa puede estar muy inclinada: se admiten líneas hasta 60 grados de la vertical
LONG_FRAC = 0.7           # candidatas: líneas de al menos el 70 % de la más larga (los bordes de la tapa)


# ---------------------------------------------------------------- ángulos
def posture_angles(E, C, H):
    """E, C, H = (x, y) en píxeles. Devuelve (theta_CV, theta_T) en grados."""
    xE, yE = E
    xC, yC = C
    xH, yH = H
    theta_cv = math.degrees(math.atan2(abs(yE - yC), abs(xE - xC)))
    theta_t = math.degrees(math.atan2(abs(xC - xH), abs(yC - yH)))
    return theta_cv, theta_t


# ---------------------------------------------------------------- borde de la pantalla
def detect_screen_edge(frame_bgr, pc_roi, person_x):
    """
    Busca con Canny + HoughLinesP la línea casi vertical del ROI del ordenador más cercana a
    la persona (el borde de la pantalla que mira hacia ella).
    Devuelve el segmento (x1, y1, x2, y2) en coordenadas de la imagen completa, o None.
    También devuelve la imagen de bordes (para el informe).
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

    # Candidatas: líneas poco inclinadas. De ellas se quedan las LARGAS (los bordes de la tapa son
    # los segmentos más largos del recuadro; los bordes del fondo suelen ser cortos) y, entre esas,
    # la más cercana a la persona.
    cands = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        tilt = math.degrees(math.atan2(abs(x2 - x1), abs(y2 - y1)))   # 0 = vertical
        if tilt > MAX_TILT_DEG:
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        cands.append((length, (x1 + x, y1 + y, x2 + x, y2 + y)))       # a coordenadas de imagen
    if not cands:
        return None, edges
    max_len = max(c[0] for c in cands)
    long_ones = [seg for length, seg in cands if length >= LONG_FRAC * max_len]
    best = min(long_ones, key=lambda seg: abs((seg[0] + seg[2]) / 2 - person_x))
    return best, edges


def screen_edge_candidates(frame_bgr, pc_roi, person_x, max_n=8):
    """
    Todas las líneas de Hough del recuadro del ordenador que pueden ser el borde de la pantalla,
    ordenadas: primero la que elegiría detect_screen_edge, después las demás de más larga a más corta.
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


def screen_x_at(segment, y_query):
    """x del borde de la pantalla a la altura y_query (recta que pasa por el segmento)."""
    x1, y1, x2, y2 = segment
    if y2 == y1:
        return (x1 + x2) / 2
    return x1 + (y_query - y1) * (x2 - x1) / (y2 - y1)


# ---------------------------------------------------------------- escala
def measure_scale(frame_bgr, ref_roi, w_ref_cm=W_REF_CM):
    """
    Mide el ancho en píxeles de la pegatina de escala dentro de ref_roi y devuelve
    (s, máscara, rectángulo medido), con s = W_ref / w_ref (cm por píxel) o None si no se encuentra.
    """
    x, y, w, h = ref_roi
    hsv = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] >= S_MIN).astype(np.uint8) * 255                # umbral de saturación
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None, mask, None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))                  # la componente más grande
    bx, by, w_ref_px, h_ref_px = (int(v) for v in stats[i, :4])
    if w_ref_px < 5:
        return None, mask, None
    box = (x + bx, y + by, w_ref_px, h_ref_px)                           # en coordenadas de la imagen
    return w_ref_cm / w_ref_px, mask, box


def closest_point(segment, P):
    """Punto del segmento del borde de la pantalla más cercano a P (proyección acotada al segmento)."""
    x1, y1, x2, y2 = (float(v) for v in segment)
    vx, vy = x2 - x1, y2 - y1
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else ((P[0] - x1) * vx + (P[1] - y1) * vy) / L2
    t = min(max(t, 0.0), 1.0)
    return x1 + t * vx, y1 + t * vy


def pixel_distance(E, segment):
    """d_px = || E - Q ||, con Q el punto de la pantalla más cercano a E."""
    qx, qy = closest_point(segment, E)
    return math.hypot(E[0] - qx, E[1] - qy)


def distance_cm(E, screen_segment, scale, eye_offset=EYE_OFFSET_CM):
    """Distancia ojo-pantalla: d = s * ||E - Q|| - offset_oreja_ojo."""
    if screen_segment is None or scale is None:
        return None
    return max(scale * pixel_distance(E, screen_segment) - eye_offset, 0.0)