
"""HastaVaani - Offline Windows text-to-speech."""

import queue
import threading


class Speaker:

    def __init__(self):
        self.q = queue.Queue()

        self.thread = threading.Thread(
            target=self._worker,
            daemon=True
        )

        self.thread.start()

    def _worker(self):

        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()

        try:
            voice = win32com.client.Dispatch(
                "SAPI.SpVoice"
            )

            voice.Rate = 0
            voice.Volume = 100

            print("[Speech] Engine ready")

            while True:

                text = self.q.get()

                try:
                    print("[Speaking]", text)
                    voice.Speak(str(text))

                except Exception as e:
                    print("[Speech error]", e)

                finally:
                    self.q.task_done()

        finally:
            pythoncom.CoUninitialize()

    def say(self, text):

        if text and str(text).strip():
            self.q.put(str(text))
