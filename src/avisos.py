"""
avisos.py - cuándo avisar y la voz.

Para no estar avisando todo el rato: solo se avisa si la mala postura (o la mala
distancia) dura más de 5 segundos, y luego se espera 15 s antes de repetir el mismo
aviso. Además para volver a "bien" hay que mejorar un poco más que el umbral
(histéresis), si no estaría cambiando de bien a mal todo el rato en el límite.

La voz es la de Windows (SAPI, hace falta pywin32) y va en otro hilo para que el
vídeo no se quede congelado mientras habla. También guarda los datos de la sesión
para el informe que sale al terminar.

No se ejecuta solo, lo usa main.py.
"""

import queue
import threading
import time

T_PERSIST = 5.0 # s que tiene que durar la mala postura antes de avisar
T_COOLDOWN = 15.0 # s mínimos entre dos avisos de la misma regla


# --- voz en un hilo aparte ---
class Voice:
    """
    Dice los avisos con la voz de Windows (SAPI) en otro hilo. Si no funciona, los
    avisos solo salen escritos en la terminal.
    """

    def __init__(self):
        self.q = queue.Queue()
        self.pending = set() # avisos en cola o sonando
        self.lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    # --- motor de voz ---
    def _make_sapi(self):
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        for v in voice.GetVoices(): # voz en español si la hay
            if "spanish" in v.GetDescription().lower() or "espa" in v.GetDescription().lower():
                voice.Voice = v
                break
        return lambda text: voice.Speak(text)

    def _worker(self):
        try:
            speak = self._make_sapi()
            print("Voz: SAPI (win32com)")
        except Exception as e:
            speak = None
            print(f"Voz: SAPI no disponible ({e}); los avisos solo se escriben en la terminal")
        while True:
            text = self.q.get()
            try:
                if speak is not None:
                    speak(text)
                else:
                    print("[VOZ]", text)
            except Exception as e:
                print("[VOZ] error:", e, "->", text)
            with self.lock:
                self.pending.discard(text)

    def say(self, text):
        """
        Mete el aviso en la cola. Si ya está hablando lo dice después, y si ese mismo
        aviso ya está esperando no lo repite.

        Entrada: text (mensaje a decir)
        Salida: nada
        """
        print("[AVISO]", text) # siempre queda también en la terminal
        with self.lock:
            if text in self.pending:
                return
            self.pending.add(text)
        self.q.put(text)


# --- reglas con histéresis ---
class Rule:
    """
    Una regla de aviso (cuello, espalda, cerca o lejos). is_bad e is_good hacen la
    histéresis: pasa a mal con is_bad y solo vuelve a bien con is_good.
    """

    def __init__(self, name, message, is_bad, is_good):
        self.name, self.message = name, message
        self.is_bad, self.is_good = is_bad, is_good
        self.bad = False
        self.bad_since = None
        self.last_alert = -1e9

    def update(self, value, now):
        """
        Actualiza la regla con el valor nuevo. Devuelve el mensaje si toca avisar y si
        no None (value=None quiere decir que no hay medida).

        Entrada: value (ángulo o distancia, o None), now (instante actual en s)
        Salida: el mensaje si toca avisar, si no None
        """
        if value is None:
            # sin medida (pegatina perdida) la regla no cuenta como mala
            self.bad, self.bad_since = False, None
            return None
        if not self.bad and self.is_bad(value):
            self.bad, self.bad_since = True, now
        elif self.bad and self.is_good(value):
            self.bad, self.bad_since = False, None
        if (self.bad and self.bad_since is not None
                and now - self.bad_since >= T_PERSIST
                and now - self.last_alert >= T_COOLDOWN):
            self.last_alert = now
            return self.message
        return None


def default_rules(cv_min=60.0, t_max=8.0, d_min=40.0, d_max=70.0, margin=3.0):
    """
    Umbrales de partida; con la tecla p se cambian por los de la postura de cada
    persona.

    Entrada: cv_min, t_max (umbrales de los ángulos), d_min, d_max (distancias en cm),
        margin (histéresis en grados)
    Salida: diccionario con las 4 reglas: neck, back, too_close y too_far
    """
    return {
        "neck": Rule("neck", "Posiciona tu cuello recto",
                     lambda v: v < cv_min, lambda v: v > cv_min + margin),
        "back": Rule("back", "Endereza la espalda",
                     lambda v: v > t_max, lambda v: v < t_max - margin),
        "too_close": Rule("too_close", "Aléjate de la pantalla",
                          lambda v: v < d_min, lambda v: v > d_min + 2),
        "too_far": Rule("too_far", "Acércate a la pantalla",
                        lambda v: v > d_max, lambda v: v < d_max - 2),
    }


class AlertManager:
    def __init__(self, voice=None, rules=None):
        self.voice = voice
        self.rules = rules or default_rules()
        self.last_message, self.last_message_t = "", -1e9
        # estadísticas de la sesión
        self.t_good = 0.0
        self.t_total = 0.0
        self.history = [] # (t, theta_CV, theta_T, d)
        self._t_prev = None

    def update(self, theta_cv, theta_t, d, now=None):
        now = time.time() if now is None else now
        values = {"neck": theta_cv, "back": theta_t, "too_close": d, "too_far": d}
        for key, rule in self.rules.items():
            msg = rule.update(values[key], now)
            if msg:
                self.last_message, self.last_message_t = msg, now
                if self.voice:
                    self.voice.say(msg)
        # tiempo con buena postura (solo contamos cuando se puede medir algún ángulo)
        if self._t_prev is not None and (theta_cv is not None or theta_t is not None):
            dt = now - self._t_prev
            self.t_total += dt
            if not self.bad_posture():
                self.t_good += dt
        self._t_prev = now
        self.history.append((now, theta_cv, theta_t, d))

    def bad_posture(self):
        return self.rules["neck"].bad or self.rules["back"].bad

    def bad_distance(self):
        return self.rules["too_close"].bad or self.rules["too_far"].bad

    def good_ratio(self):
        """
        Porcentaje del tiempo con buena postura.

        Entrada: nada
        Salida: porcentaje de tiempo con buena postura, o None si aún no hay medidas
        """
        return 100.0 * self.t_good / self.t_total if self.t_total > 0 else None
