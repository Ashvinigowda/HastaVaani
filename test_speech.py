from speech import Speaker

speaker = Speaker()

speaker.say("Hello")
speaker.say("Good morning")
speaker.say("Thank you")
speaker.say("Welcome to Hasta Vaani")
speaker.say("How are you")

speaker.q.join()

print("Speech test completed")