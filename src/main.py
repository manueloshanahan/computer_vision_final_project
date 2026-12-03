"""
Monitor de postura y distancia — programa principal.

Fases:
  1. BLOQUEO     -> seguridad.run_security (código Morse con 4 tarjetas)
  2. SELECCIÓN   -> pegatinas E, C, H (con tracker), ROI fijo del ordenador y pegatina de escala
  3. VIGILANCIA  -> tracker + ángulos + distancia + avisos por voz + información en el vídeo

Teclas en vigilancia: q / ESC = salir, r = volver a seleccionar, l = bloquear (pide el código),
p = guardar la postura actual como "postura correcta" (los umbrales se ajustan a la persona),
m = calibrar la escala sentándose a D_KNOWN_CM (medido con metro) del ojo a la pantalla.
Al salir se muestra el informe de la sesión (porcentaje de tiempo con buena postura y
gráfica de los ángulos).

Archivos necesarios en la misma carpeta: calibracion.npz, tracker.py, seguridad.py,
medidas.py, avisos.py.
"""

import os
import time
import unicodedata
import cv2
import numpy as np

from tracker import (load_undistort_maps, create_trackers, select_regions, draw_pc_roi,
                     CAMERA_INDEX, WIDTH, HEIGHT)
from seguridad import run_security
from medidas import (posture_angles, detect_screen_edge, screen_edge_candidates, closest_point, pixel_distance, measure_scale, distance_cm,
                     W_REF_CM, EYE_OFFSET_CM)
from avisos import Voice, AlertManager, default_rules

DEBUG = {}                 # datos para dibujar (rectángulo medido de la pegatina de escala)
D_KNOWN_CM = 60.0          # tecla m: distancia ojo-pantalla real (medida con metro) para calibrar la escala
T_PAUSE = 45 * 60          # recordatorio de pausa (s)
HOLD_FRAMES = 60           # fotogramas (~2 s) que se usa la última posición de una pegatina perdida
CV_TOL = 5.0               # grados que puede bajar theta_CV respecto a la postura correcta
T_TOL = 4.0                # grados que puede subir theta_T respecto a la postura correcta
T_LOST = 3.0               # s con alguna pegatina perdida antes de avisar
T_LOST_REPEAT = 15.0       # s mínimos entre dos avisos de pegatinas perdidas
GREEN, RED, WHITE, YELLOW = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 255, 255)


def read_frame(cap, map1, map2):
    ret, frame = cap.read()
    if not ret:
        return None
    return cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)


def capture_photo(cap, map1, map2):
    """
    Vídeo en directo hasta que se pulsa ESPACIO: así la persona se coloca con calma y la
    foto para seleccionar las pegatinas se hace cuando está lista.
    """
    while True:
        frame = read_frame(cap, map1, map2)
        if frame is None:
            return None
        view = frame.copy()
        cv2.rectangle(view, (10, 10), (1100, 60), (0, 0, 0), -1)
        cv2.putText(view, "Colocate y pulsa ESPACIO para hacer la foto (q = salir)", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, YELLOW, 2)
        cv2.imshow("Foto para seleccionar", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            cv2.destroyWindow("Foto para seleccionar")
            return frame
        if key == ord('q') or key == 27:
            cv2.destroyWindow("Foto para seleccionar")
            return None


def choose_screen_edge(frame, pc_roi, candidates):
    """
    Muestra la línea de Hough elegida como borde de la pantalla. Si no es la buena, n pasa a la
    siguiente candidata; ENTER (o ESPACIO) la acepta.
    """
    if not candidates:
        return None
    i = 0
    while True:
        view = frame.copy()
        x, y, w, h = pc_roi
        cv2.rectangle(view, (x, y), (x + w, y + h), (255, 0, 255), 2)
        for j, (x1, y1, x2, y2) in enumerate(candidates):
            color, thick = ((0, 255, 255), 4) if j == i else ((120, 120, 120), 1)
            cv2.line(view, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        cv2.rectangle(view, (10, 10), (1100, 60), (0, 0, 0), -1)
        cv2.putText(view, f"Borde de la pantalla {i + 1}/{len(candidates)}: n = siguiente, ENTER = aceptar",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2)
        cv2.imshow("Borde de la pantalla", view)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('n'):
            i = (i + 1) % len(candidates)
        elif key in (13, 10, ord(' ')):
            cv2.destroyWindow("Borde de la pantalla")
            return candidates[i]


def setup(cap, map1, map2):
    """Fase de selección. Devuelve trackers, ROI del ordenador, borde de pantalla y escala."""
    frame = capture_photo(cap, map1, map2)
    if frame is None:
        return None                                       # se ha salido con q / ESC
    trackers, pc_roi = create_trackers(frame)
    ref_roi = select_regions(frame, ["Pegatina de escala"])[0]

    scale, ref_mask, ref_box = measure_scale(frame, ref_roi)
    DEBUG["scale_box"] = ref_box
    if scale is not None:
        print(f"Escala: la pegatina mide {ref_box[2]} px de ancho y {W_REF_CM} cm -> "
              f"s = {scale:.4f} cm/px. Comprobad que el rectangulo cian rodea SOLO la pegatina.")
    person_x = trackers[0].center[0]                      # posición de E
    candidates, edges = screen_edge_candidates(frame, pc_roi, person_x)
    screen = choose_screen_edge(frame, pc_roi, candidates)
    if scale is None:
        print("Aviso: no se encuentra la pegatina de escala; no se medirá la distancia.")
    if screen is None:
        print("Aviso: no se encuentra el borde de la pantalla; no se medirá la distancia.")

    # Imágenes intermedias para el informe (secuencia de transformación)
    os.makedirs("pasos_medidas", exist_ok=True)
    x, y, w, h = pc_roi
    cv2.imwrite("pasos_medidas/1_roi_ordenador.png", frame[y:y + h, x:x + w])
    cv2.imwrite("pasos_medidas/2_canny.png", edges)
    cv2.imwrite("pasos_medidas/3_mascara_escala.png", ref_mask)
    return trackers, pc_roi, screen, scale


def ascii_text(text):
    """cv2.putText no dibuja tildes: se quitan solo para mostrarlas en pantalla."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def draw_overlay(frame, trackers, pc_roi, screen, alerts, theta_cv, theta_t, d, fps, eta, scale=None):
    """Información superpuesta en el vídeo."""
    for t in trackers:
        t.draw(frame)
    draw_pc_roi(frame, pc_roi)
    if DEBUG.get("scale_box") is not None:
        bx, by, bw, bh = DEBUG["scale_box"]
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 255, 0), 2)
        cv2.putText(frame, f"escala {bw}px", (bx, by + bh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    E, C, H = [tuple(int(v) for v in t.center) for t in trackers]
    posture_color = RED if alerts.bad_posture() else GREEN
    cv2.line(frame, E, C, RED if alerts.rules["cuello"].bad else GREEN, 3)
    cv2.line(frame, C, H, RED if alerts.rules["espalda"].bad else GREEN, 3)

    if screen is not None:
        x1, y1, x2, y2 = screen
        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), YELLOW, 2)
        if d is not None:
            Q = tuple(int(v) for v in closest_point(screen, E))
            dist_color = RED if alerts.bad_distance() else GREEN
            cv2.arrowedLine(frame, E, Q, dist_color, 2, tipLength=0.03)
            cv2.arrowedLine(frame, Q, E, dist_color, 2, tipLength=0.03)

    # Panel de valores
    lines = [f"FPS: {fps:.1f}",
             f"theta_CV: {theta_cv:.1f} deg" if theta_cv is not None else "theta_CV: --",
             f"theta_T:  {theta_t:.1f} deg" if theta_t is not None else "theta_T: --",
             f"d: {d:.1f} cm" if d is not None else
             ("d: -- (sin borde de pantalla)" if screen is None else
              "d: -- (sin pegatina de escala)" if scale is None else "d: --"),
             f"Buena postura: {eta:.0f} %" if eta is not None else "Buena postura: --"]
    if not getattr(alerts, "calibrated", False):
        lines.append("Sientate recto y pulsa p")
    # Panel arriba a la derecha
    panel_w = 450
    x0 = frame.shape[1] - panel_w - 10
    cv2.rectangle(frame, (x0, 10), (x0 + panel_w, 30 + 32 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        color = posture_color if i in (1, 2) else YELLOW if i == 5 else WHITE
        cv2.putText(frame, text, (x0 + 10, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Último aviso, visible 3 s
    if time.time() - alerts.last_message_t < 3.0:
        cv2.putText(frame, ascii_text(alerts.last_message).upper(), (20, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, RED, 4)


def session_report(alerts):
    eta = alerts.good_ratio()
    print("\n===== Informe de la sesión =====")
    print(f"Tiempo vigilado: {alerts.t_total / 60:.1f} min")
    print(f"Tiempo con buena postura: {eta:.1f} %" if eta is not None else "Sin medidas.")
    try:
        import matplotlib.pyplot as plt
        h = [r for r in alerts.history if r[1] is not None]
        if not h:
            return
        t0 = h[0][0]
        t = [(r[0] - t0) / 60 for r in h]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(t, [r[1] for r in h], label="theta_CV (cuello)")
        ax.plot(t, [r[2] for r in h], label="theta_T (tronco)")
        ax.set_xlabel("Tiempo (min)")
        ax.set_ylabel("Ángulo (grados)")
        ax.set_title(f"Sesión: {eta:.0f} % del tiempo con buena postura")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig("informe_sesion.png", dpi=150)
        print("Gráfica guardada en informe_sesion.png")
        plt.show()
    except ImportError:
        pass


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        print(f"No se puede abrir la cámara (índice {CAMERA_INDEX}).")
        return
    map1, map2 = load_undistort_maps()
    voice = Voice()

    def on_security_event(event):
        if event == "erroneo":
            voice.say("Código erróneo")
        elif event == "correcto":
            voice.say("Acceso concedido")

    # 1. BLOQUEO
    if not run_security(cap, map1, map2, on_event=on_security_event):
        cap.release()
        return

    # 2. SELECCIÓN
    selection = setup(cap, map1, map2)
    if selection is None:
        cap.release()
        cv2.destroyAllWindows()
        return
    trackers, pc_roi, screen, scale = selection
    alerts = AlertManager(voice)
    session_start = last_pause = time.time()
    lost_since, last_lost_alert = None, -1e9

    # 3. VIGILANCIA
    t_prev, fps = time.time(), 0.0
    while True:
        frame = read_frame(cap, map1, map2)
        if frame is None:
            break
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        found = [t.update(frame_hsv)[1] for t in trackers]
        # Una pegatina perdida hace poco sigue siendo útil: se usa su última posición
        # (la que mantiene el filtro de Kalman) durante HOLD_FRAMES fotogramas
        usable = [f or t.lost <= HOLD_FRAMES for t, f in zip(trackers, found)]
        E, C, H = [t.center for t in trackers]
        cv_all, t_all = posture_angles(E, C, H)
        # Cada ángulo solo necesita sus dos pegatinas: theta_CV (E, C) y theta_T (C, H)
        theta_cv = cv_all if usable[0] and usable[1] else None
        theta_t = t_all if usable[1] and usable[2] else None
        d = distance_cm(E, screen, scale) if usable[0] else None
        alerts.update(theta_cv, theta_t, d)

        now = time.time()

        # Alguna pegatina perdida mucho tiempo: se avisa para que la persona se coloque de perfil
        if all(found):
            lost_since = None
        else:
            lost_since = now if lost_since is None else lost_since
            if now - lost_since >= T_LOST and now - last_lost_alert >= T_LOST_REPEAT:
                missing = ", ".join(t.name.split()[0] for t, f in zip(trackers, found) if not f)
                voice.say("No veo las pegatinas. Ponte de perfil a la cámara")
                alerts.last_message, alerts.last_message_t = f"No veo: {missing}", now
                last_lost_alert = now

        # Recordatorio de pausas (ampliación)
        if now - last_pause >= T_PAUSE:
            voice.say("Llevas mucho tiempo sentado. Haz una pausa")
            alerts.last_message, alerts.last_message_t = "Haz una pausa", now
            last_pause = now

        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        draw_overlay(frame, trackers, pc_roi, screen, alerts, theta_cv, theta_t, d, fps,
                     alerts.good_ratio(), scale)
        cv2.imshow("Monitor de postura", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        if key == ord('m') and screen is not None:
            # Calibración de la escala con una distancia conocida: s = (D_real + offset) / d_px
            d_px = pixel_distance(E, screen)
            if d_px > 5:
                scale = (D_KNOWN_CM + EYE_OFFSET_CM) / d_px
                print(f"Escala calibrada con distancia conocida de {D_KNOWN_CM} cm: s = {scale:.4f} cm/px")
                voice.say("Distancia calibrada")
                alerts.last_message, alerts.last_message_t = "Distancia calibrada", time.time()
        if key == ord('p') and theta_cv is not None and theta_t is not None:
            # Calibración personal: la postura actual es la correcta; se avisa al alejarse de ella
            alerts.rules.update({k: v for k, v in default_rules(cv_min=theta_cv - CV_TOL,
                                                                t_max=theta_t + T_TOL).items()
                                 if k in ("cuello", "espalda")})
            print(f"Postura correcta guardada: theta_CV = {theta_cv:.1f}, theta_T = {theta_t:.1f}. "
                  f"Aviso si theta_CV < {theta_cv - CV_TOL:.1f} o theta_T > {theta_t + T_TOL:.1f}")
            alerts.calibrated = True
            alerts.t_good = alerts.t_total = 0.0       # el porcentaje empieza a contar desde aquí
            voice.say("Postura correcta guardada")
            alerts.last_message, alerts.last_message_t = "Postura correcta guardada", time.time()
        if key == ord('r'):
            selection = setup(cap, map1, map2)
            if selection is None:
                break
            trackers, pc_roi, screen, scale = selection
        if key == ord('l'):                              # bloqueo rápido (ampliación)
            cv2.destroyWindow("Monitor de postura")
            if not run_security(cap, map1, map2, on_event=on_security_event):
                break
            selection = setup(cap, map1, map2)
            if selection is None:
                break
            trackers, pc_roi, screen, scale = selection

    cap.release()
    cv2.destroyAllWindows()
    session_report(alerts)


if __name__ == "__main__":
    main()