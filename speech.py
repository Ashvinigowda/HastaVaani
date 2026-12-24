"""HastaVaani - Multilingual text-to-speech."""

import queue
import threading
import hashlib
import time
from pathlib import Path

from translations import translate


class Speaker:

    def __init__(self):
        self.q = queue.Queue()
        self.language = "en"

        self.cache_dir = Path("data/audio_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.thread = threading.Thread(
            target=self._worker,
            daemon=True
        )

        self.thread.start()

    def set_language(self, language):

        languages = {
            "english": "en",
            "hindi": "hi",
            "kannada": "kn",
            "en": "en",
            "hi": "hi",
            "kn": "kn"
        }

        self.language = languages.get(
            language.lower(), "en"
        )

        print("[Speech] Language:", self.language)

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

            print("[Speech] Multilingual engine ready")

            while True:

                text, language = self.q.get()

                try:
                    translated = translate(text, language)

                    print(
                        f"[Speaking - {language}]",
                        translated
                    )

                    if language == "en":
                        voice.Speak(translated)

                    elif translated == text:
                        print("[Speech] Translation unavailable")
                        voice.Speak(text)

                    else:
                        self._speak_multilingual(
                            translated, language
                        )

                except Exception as e:
                    print("[Speech error]", e)

                finally:
                    self.q.task_done()

        finally:
            pythoncom.CoUninitialize()

    def _speak_multilingual(self, text, language):

        from gtts import gTTS
        import pygame

        if not pygame.mixer.get_init():
            pygame.mixer.init()

        key = hashlib.sha256(
            f"{language}:{text}".encode("utf-8")
        ).hexdigest()

        filename = self.cache_dir / f"{key}.mp3"

        if not filename.exists():

            print("[Speech] Generating audio...")

            temp_file = filename.with_suffix(".tmp")

            try:
                tts = gTTS(
                    text=text,
                    lang=language,
                    timeout=10
                )

                tts.save(str(temp_file))
                temp_file.replace(filename)

            finally:
                if temp_file.exists():
                    temp_file.unlink()

        else:
            print("[Speech] Using cached audio")

        pygame.mixer.music.load(str(filename))
        pygame.mixer.music.play()

        try:
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)

        finally:
            pygame.mixer.music.unload()

    def say(self, text):

        if text and str(text).strip():

            self.q.put((
                str(text),
                self.language
            ))