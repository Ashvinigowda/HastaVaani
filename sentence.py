
"""Offline sentence formation for HastaVaani."""

import re


PHRASES = {
    ("hello",): "Hello.",
    ("thank_you",): "Thank you.",
    ("good_morning",): "Good morning.",
    ("good_afternoon",): "Good afternoon.",
    ("good_evening",): "Good evening.",
    ("good_night",): "Good night.",
    ("how_are_you",): "How are you?",
    ("yes",): "Yes.",
    ("no",): "No.",
    ("okay",): "Okay.",
    ("alright",): "Alright.",
    ("sorry",): "Sorry.",
    ("i", "student"): "I am a student.",
    ("i", "teacher"): "I am a teacher.",
    ("i", "doctor"): "I am a doctor.",
    ("i", "patient"): "I am a patient.",
    ("i", "go", "school"): "I go to school.",
    ("i", "go", "hospital"): "I go to the hospital.",
    ("i", "go", "market"): "I go to the market.",
    ("i", "go", "house"): "I go to the house.",
    ("i", "drink", "water"): "I drink water.",
    ("i", "drink", "tea"): "I drink tea.",
    ("i", "eat", "food"): "I eat food.",
    ("i", "need", "water"): "I need water.",
    ("i", "need", "help"): "I need help.",
    ("i", "need", "doctor"): "I need a doctor.",
    ("you", "okay"): "Are you okay?",
    ("you", "alright"): "Are you alright?",
    ("you", "student"): "Are you a student?",
    ("please", "help"): "Please help.",
    ("please", "sit"): "Please sit.",
    ("thank", "you"): "Thank you.",
    ("good", "morning"): "Good morning.",
    ("good", "night"): "Good night.",
}


PLACES = {
    "hospital", "school", "market", "library",
    "office", "restaurant", "bathroom",
    "kitchen", "park", "bank", "temple",
    "train_station", "university", "court",
    "bedroom", "store_or_shop"
}


PROFESSIONS = {
    "doctor", "teacher", "student", "lawyer",
    "artist", "actor", "manager", "reporter",
    "author", "soldier", "secretary",
    "waiter", "player", "patient"
}


GREETINGS = {
    "hello", "good_morning", "good_afternoon",
    "good_evening", "good_night"
}


def normalize(glosses):

    return [
        str(word).strip().lower().replace(" ", "_")
        for word in glosses
        if str(word).strip()
        and str(word).strip().lower() != "idle"
    ]


def display(word):

    return word.replace("_", " ")


def format_sentence(text, question=False):

    text = text.strip()

    if not text:
        return ""

    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\bindia\b", "India", text)

    text = text[0].upper() + text[1:]

    if text[-1] not in ".?!":
        text += "?" if question else "."

    return text


def article(word):

    name = display(word)

    if name[0].lower() in "aeiou":
        return "an " + name

    return "a " + name


def raw_sentence(glosses, alphabet=False):

    words = normalize(glosses)

    if alphabet:
        return "".join(words).upper()

    return " ".join(display(w) for w in words)


def build_sentence(glosses, alphabet=None):

    words = normalize(glosses)

    if not words:
        return ""

    # Alphabet and number spelling

    if alphabet is None:
        alphabet = all(len(w) == 1 for w in words)

    if alphabet:
        return "".join(words).upper()

    # Exact sentence patterns

    key = tuple(words)

    if key in PHRASES:
        return PHRASES[key]

    # Greeting followed by another sentence

    if len(words) > 1 and words[0] in GREETINGS:

        greeting = PHRASES[(words[0],)]

        remaining = build_sentence(
            words[1:], alphabet=False
        )

        return greeting + " " + remaining

    # Questions about places

    if len(words) == 2:

        first, second = words

        if first == "where" and second in PLACES:

            return format_sentence(
                "where is the " + display(second),
                question=True
            )

        if first == "what" and second == "time":
            return "What time?"

    # Subject and profession

    if len(words) == 2:

        subject, profession = words

        if profession in PROFESSIONS:

            verbs = {
                "i": "am",
                "he": "is",
                "she": "is",
                "you": "are"
            }

            if subject in verbs:

                return format_sentence(
                    subject + " "
                    + verbs[subject] + " "
                    + article(profession)
                )

    # Subject + go + destination

    if len(words) == 3:

        subject, verb, place = words

        if (
            subject in {"i", "you", "we", "they", "he", "she"}
            and verb == "go"
            and place in PLACES
        ):

            action = (
                "goes" if subject in {"he", "she"}
                else "go"
            )

            return format_sentence(
                subject + " " + action
                + " to the " + display(place)
            )

    # Preserve all words for unmatched patterns

    text = raw_sentence(words)

    return format_sentence(text)
