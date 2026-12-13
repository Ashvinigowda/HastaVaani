
import tkinter as tk
import cv2
import threading
import queue

from PIL import Image, ImageTk
from sign_player import SignPlayer

root = tk.Tk()
root.title("HastaVaani - Playback Test")
root.geometry("800x650")
root.configure(bg="#0B1120")

player = SignPlayer()
frames = queue.Queue(maxsize=1)
messages = queue.Queue()
running = False
closing = False

preview = tk.Label(
    root,
    bg="#050914",
    fg="white",
    text="Click Start Playback"
)

preview.pack(
    fill="both",
    expand=True,
    padx=15,
    pady=15
)

status = tk.Label(
    root,
    text="Ready",
    bg="#0B1120",
    fg="white",
    font=("Arial", 14)
)

status.pack(pady=5)


def receive_frame(result):

    try:
        frames.get_nowait()
    except queue.Empty:
        pass

    frames.put_nowait(result)


def worker():

    try:

        player.play(
            on_frame=receive_frame,
            on_status=lambda text:
                messages.put(("status", text))
        )

    except Exception as e:

        messages.put(("status", str(e)))

    finally:

        messages.put(("finished", None))


def start():

    global running

    if running or closing:
        return

    player.prepare(
        "hello good morning thank you"
    )

    running = True

    start_button.config(state="disabled")
    stop_button.config(state="normal")

    threading.Thread(
        target=worker,
        daemon=True
    ).start()


def stop():

    player.stop()
    status.config(text="Stopping...")


def update():

    global running

    if closing:
        return

    try:

        result = frames.get_nowait()

        frame = cv2.cvtColor(
            result["frame"],
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame)
        image.thumbnail((720, 450))

        photo = ImageTk.PhotoImage(
            image, master=root
        )

        preview.configure(
            image=photo,
            text=""
        )

        preview.image = photo

        status.configure(
            text=result["label"].upper()
        )

    except queue.Empty:

        pass

    except Exception as e:

        status.configure(text=str(e))

    try:

        while True:

            kind, value = messages.get_nowait()

            if kind == "status":

                status.configure(text=value)

            elif kind == "finished":

                running = False

                start_button.config(
                    state="normal"
                )

                stop_button.config(
                    state="disabled"
                )

    except queue.Empty:

        pass

    finally:

        if not closing:
            root.after(30, update)


def close():

    global closing

    closing = True
    player.stop()
    root.destroy()


controls = tk.Frame(
    root,
    bg="#0B1120"
)

controls.pack(pady=15)

start_button = tk.Button(
    controls,
    text="Start Playback",
    command=start,
    bg="#0284C7",
    fg="white",
    width=20
)

start_button.pack(side="left", padx=10)

stop_button = tk.Button(
    controls,
    text="Stop",
    command=stop,
    bg="#991B1B",
    fg="white",
    width=20,
    state="disabled"
)

stop_button.pack(side="left", padx=10)

root.protocol("WM_DELETE_WINDOW", close)

root.after(30, update)
root.mainloop()
