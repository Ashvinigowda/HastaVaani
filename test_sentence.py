
from sentence import build_sentence

tests = [
    (["i", "student"], False),
    (["i", "go", "school"], False),
    (["i", "drink", "water"], False),
    (["where", "hospital"], False),
    (["where", "library"], False),
    (["you", "okay"], False),
    (["he", "doctor"], False),
    (["she", "teacher"], False),
    (["hello", "i", "student"], False),
    (["please", "help"], False),
    (["thank_you"], False),
    (["good_morning"], False),
    (["i", "go", "hospital", "help"], False),
    (["water"], False),
    (["a", "s", "h", "w", "i", "n", "i"], True),
    (["h", "e", "l", "l", "o"], True),
    (["1", "2", "3"], True),
    (["i"], False),
    ([], False)
]

print("=" * 60)
print("HASTAVAANI SENTENCE FORMATION TEST")
print("=" * 60)

for words, alphabet in tests:

    result = build_sentence(
        words, alphabet=alphabet
    )

    print("\nInput :", words)
    print("Output:", result)

print("\nTesting completed.")
