from speech import Speaker

speaker = Speaker()

for language in ["en", "hi", "kn"]:

    speaker.set_language(language)

    speaker.say("hello")
    speaker.say("thank you")
    speaker.say("water")
    speaker.say("help")

    speaker.q.join()

print("All tests completed successfully.")