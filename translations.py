TRANSLATIONS = {
    "hello": ("नमस्ते", "ನಮಸ್ಕಾರ"),
    "thank you": ("धन्यवाद", "ಧನ್ಯವಾದಗಳು"),
    "help": ("मदद", "ಸಹಾಯ"),
    "water": ("पानी", "ನೀರು"),
    "food": ("खाना", "ಆಹಾರ"),
    "yes": ("हाँ", "ಹೌದು"),
    "no": ("नहीं", "ಇಲ್ಲ"),
    "please": ("कृपया", "ದಯವಿಟ್ಟು"),
    "sorry": ("माफ़ कीजिए", "ಕ್ಷಮಿಸಿ"),
    "good morning": ("सुप्रभात", "ಶುಭೋದಯ"),
    "good afternoon": ("शुभ दोपहर", "ಶುಭ ಮಧ್ಯಾಹ್ನ"),
    "good evening": ("शुभ संध्या", "ಶುಭ ಸಂಜೆ"),
    "good night": ("शुभ रात्रि", "ಶುಭ ರಾತ್ರಿ"),
    "how are you": ("आप कैसे हैं?", "ನೀವು ಹೇಗಿದ್ದೀರಿ?"),
    "hospital": ("अस्पताल", "ಆಸ್ಪತ್ರೆ"),
    "school": ("विद्यालय", "ಶಾಲೆ"),
    "eat": ("खाना", "ತಿನ್ನು"),
    "drink": ("पीना", "ಕುಡಿ"),
    "sit": ("बैठिए", "ಕುಳಿತುಕೊಳ್ಳಿ"),
    "go": ("जाइए", "ಹೋಗಿ"),
    "where": ("कहाँ", "ಎಲ್ಲಿ"),
    "what": ("क्या", "ಏನು"),
    "tea": ("चाय", "ಚಹಾ"),
    "book": ("किताब", "ಪುಸ್ತಕ"),
    "okay": ("ठीक है", "ಸರಿ"),
    "alright": ("ठीक है", "ಸರಿ")
}


def translate(text, language="en"):
    key = text.lower().replace("_", " ").strip()

    if language == "en":
        return text

    if key in TRANSLATIONS:
        if language == "hi":
            return TRANSLATIONS[key][0]

        if language == "kn":
            return TRANSLATIONS[key][1]

    return text