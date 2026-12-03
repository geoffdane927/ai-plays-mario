# AI Plays Mario — Moondream Edition

A local AI player for the original NES Super Mario Bros. It runs the NES emulator **inside the Python application** using [nes-py](https://github.com/Kautenja/nes-py), captures its native 256×240 frame, sends that frame to local Ollama/Moondream, and executes the chosen controller action.

## Requirements

- Windows 10/11 (the emulator backend also supports Linux)
- Python **3.13 or 3.14** (nes-py publishes native wheels for these versions)
- Ollama running locally
- A legally obtained Super Mario Bros. `.nes` ROM file
- The model tag shown by `ollama list` (default: `moondream:latest`)

## Install (Windows)

1. Install Python 3.13 or 3.14 from [python.org](https://www.python.org/downloads/). Enable the Python launcher.
2. Install [Ollama](https://ollama.com/) and make sure it is running.
3. In a terminal, run:
   ```powershell
   ollama pull moondream
   ```
   If the model is already installed, skip this.
4. Download this repository and extract it.
5. Double-click `install.bat`.
6. Double-click `start.bat`.
7. Click **Load ROM**, select your own `.nes` file, then click **Start AI**.

You can also install manually:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 main.py
```

## Performance choices

- **No external emulator window:** nes-py runs in-process as a native C++ NES emulator.
- **Native vision input:** the screenshot is taken at exactly 256×240 RGB. Python does not upscale or downscale it before sending it to Ollama.
- **PNG transport:** lossless PNG avoids JPEG artefacts around tiny pixel-art sprites. The preview is enlarged only for display; that enlarged preview is never sent to the model.
- **No disk screenshots:** frames are encoded in memory and sent directly to Ollama local `/api/generate` endpoint.
- **Button release between decisions:** after each AI action, all buttons are released for 3 emulator frames (about 50 ms). This lets a new jump press register even when two consecutive decisions both choose a jump action.
- **Batched game frames:** Moondream chooses an action and a short frame count; the emulator advances those frames in native code before asking again.
- **Persistent model:** requests use `keep_alive` so Ollama can keep Moondream loaded between turns.
- **Short output:** JSON mode and a low output-token limit reduce response overhead.

The largest delay will normally be Moondream inference, not emulator execution or screenshot capture. Sending the native image avoids unnecessary Python-side resampling, but the vision model/runtime may still perform its own internal image preprocessing.

## Controls and settings

The action selector is intentionally small: NOOP, RIGHT, RIGHT+JUMP, RIGHT+RUN, RIGHT+JUMP+RUN, LEFT, JUMP, RUN, and START. Moondream chooses one action and how many frames to hold it (clamped to a safe range).

The **Manual action override** buttons let you queue a one-time controller action (especially useful for pressing START at the title screen). The override replaces the AI's next choice after the current Ollama request finishes.

Settings in the UI:
- Ollama URL (default `http://localhost:11434`)
- Model tag (default `moondream:latest`)
- Inference timeout
- Frames per decision
- Delay between decisions

When you press **Stop + Save GIF**, the app saves every emulator frame captured during that session as a native-resolution animated GIF beside the selected ROM. The GIF uses alternating 20/20/10 ms frame delays to approximate the NES 60 fps rate (GIF timing is limited to 10 ms increments). Long sessions create larger GIF files and use more memory while recording.

## Important

- This repository does **not** include a game ROM. Select a ROM file you are legally entitled to use.
- This is an experiment, not a guaranteed game-completing agent. Moondream is a vision-language model, not a model trained specifically to play platform games.
- The emulator library supports common NES cartridge mappers; unusual ROM variants may not work.
- If the ROM does not load, try a clean, unmodified iNES `.nes` dump.

## Project layout

- `main.py` — Tkinter interface, in-process emulator, native-resolution capture, Ollama client, AI controller
- `requirements.txt` — Python dependencies
- `install.bat` / `start.bat` — Windows setup and launchers

## Credits

- [nes-py](https://github.com/Kautenja/nes-py) — native NES emulator and Gymnasium interface.
- [Ollama](https://ollama.com/) — local model runtime.
- [Moondream](https://ollama.com/library/moondream) — local vision-language model.

This project is not affiliated with or endorsed by Nintendo.
