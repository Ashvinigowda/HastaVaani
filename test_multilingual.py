from gtts import gTTS
import pygame
import time
import os

pygame.mixer.init()

samples = [
    ("en", "Hello, welcome to HastaVaani"),
    ("hi", "नमस्ते, धन्यवाद"),
    ("kn", "ನಮಸ್ಕಾರ, ಧನ್ಯವಾದಗಳು")
]

for lang, text in samples:
    print(f"Testing {lang}: {text}")

    tts = gTTS(text=text, lang=lang)
    filename = f"test_{lang}.mp3"
    tts.save(filename)

    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        time.sleep(0.1)

    pygame.mixer.music.unload()
    os.remove(filename)

pygame.mixer.quit()

print("All language tests completed.")