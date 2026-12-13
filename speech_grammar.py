
import re


def correct_grammar(text):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    # Expand contractions without losing negation.

    contractions = {
        "i'm": "I am",
        "you're": "you are",
        "he's": "he is",
        "she's": "she is",
        "we're": "we are",
        "they're": "they are",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "can't": "cannot",
        "won't": "will not",
        "isn't": "is not",
        "aren't": "are not",
        "i ain't": "I am not",
    }

    text = text.lower().replace("’", "'")

    for short, full in contractions.items():

        text = re.sub(
            r"\b" + re.escape(short) + r"\b",
            full,
            text,
            flags=re.IGNORECASE
        )

    # Conservative grammar corrections.

    rules = [
        (r"\bi go school\b", "I go to school"),
        (r"\bi go hospital\b", "I go to the hospital"),
        (r"\bi go market\b", "I go to the market"),
        (r"\bi going\b", "I am going"),
        (r"\bi student\b", "I am a student"),
        (r"\bi teacher\b", "I am a teacher"),
        (r"\bi doctor\b", "I am a doctor"),
        (r"\bi need doctor\b", "I need a doctor"),
        (r"\bwhere hospital\b", "where is the hospital"),
        (r"\bwhere school\b", "where is the school"),
        (r"\bwhere market\b", "where is the market"),
        (r"\bhe go\b", "he goes"),
        (r"\bshe go\b", "she goes"),
    ]

    for pattern, replacement in rules:

        text = re.sub(
            pattern,
            replacement,
            text,
            flags=re.IGNORECASE
        )

    text = re.sub(r"\bi\b", "I", text)

    text = text[0].upper() + text[1:]

    if text[-1] not in ".!?":

        if text.lower().startswith(
            ("where ", "what ", "when ", "why ", "how ")
        ):
            text += "?"
        else:
            text += "."

    return text


if __name__ == "__main__":

    tests = [
        "i go school now",
        "i going to school",
        "i ain't going to school",
        "i student",
        "where hospital",
        "i need doctor",
        "i don't need medicine",
        "hello thank you"
    ]

    for text in tests:

        print("Original :", text)
        print("Corrected:", correct_grammar(text))
        print()
