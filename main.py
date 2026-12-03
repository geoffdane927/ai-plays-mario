import base64
import io
import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import requests
from PIL import Image, ImageTk

APP_NAME = "AI Plays Mario — Moondream"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "moondream:latest"
RELEASE_FRAMES = 3  # Briefly release every controller button between AI decisions.

ACTIONS = [
    [], ["right"], ["right", "A"], ["right", "B"],
    ["right", "A", "B"], ["left"], ["A"], ["B"], ["start"],
]
ACTION_NAMES = [
    "NOOP", "RIGHT", "RIGHT_JUMP", "RIGHT_RUN", "RIGHT_JUMP_RUN",
    "LEFT", "JUMP", "RUN", "START",
]
ACTION_INDEX = {name: i for i, name in enumerate(ACTION_NAMES)}

SYSTEM_PROMPT = """You are actively playing the original NES game Super Mario Bros.
IMPORTANT: You MUST inspect the actual image attached to THIS request. Do not copy
placeholder text, repeat this instruction, or assume the scene from earlier turns.

Return one JSON object with exactly these keys:
- observation: a short, specific description of what is visibly on the screen.
- goal: what Mario should try to do next, based on the visible scene.
- action: exactly one of NOOP, RIGHT, RIGHT_JUMP, RIGHT_RUN, RIGHT_JUMP_RUN,
  LEFT, JUMP, RUN, START.
- frames: an integer from 4 through 24.

Action meanings:
NOOP = release all buttons; RIGHT = walk right; RIGHT_JUMP = move right and jump;
RIGHT_RUN = move right while running; RIGHT_JUMP_RUN = run right and jump;
LEFT = move left; JUMP = jump in place; RUN = run in place; START = press Start.

Gameplay guidance:
- On the title screen, use START.
- On a clear, safe stretch of ground, usually use RIGHT or RIGHT_RUN, not jump.
- Jump only when the screenshot shows a reason, such as an approaching enemy,
  gap, pipe, or block that must be cleared.
- If Mario is already airborne, do not keep issuing jump; use RIGHT or NOOP.
- Choose a fresh action from the current screenshot, not by blindly repeating
  the previous action. Use a short frame count when danger is close.
- Describe only things you can actually see. If uncertain, say so in observation.

The values in observation and goal must be real descriptions, never the literal
phrases "brief visible description" or "immediate goal". Output JSON only.
"""


def encode_native_png(frame):
    """Encode the emulator's original 256x240 RGB pixels; never resize."""
    image = Image.fromarray(frame)
    if image.size != (256, 240):
        raise RuntimeError(f"Unexpected frame size {image.size}; expected 256x240.")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), image


class OllamaClient:
    def __init__(self, base_url, model, timeout):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()

    def test(self):
        response = self.session.get(self.base_url + "/api/tags", timeout=8)
        response.raise_for_status()
        return [m.get("name", "") for m in response.json().get("models", [])]

    def decide(self, image_b64, previous_action, previous_observation):
        prompt = (
            SYSTEM_PROMPT
            + "\nPrevious action: " + previous_action
            + "\nPrevious observation: " + previous_observation
            + "\nChoose the next action for this screenshot."
        )
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "format": "json",
            "keep_alive": "10m",
            "options": {"temperature": 0.1, "num_predict": 96},
        }
        response = self.session.post(
            self.base_url + "/api/generate", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        raw = response.json().get("response", "").strip()
        if not raw:
            raise RuntimeError("Ollama returned an empty response.")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Ollama returned JSON that was not an object: {raw[:300]}")
        parsed["_raw_response"] = raw
        return parsed


class EmulatorWorker:
    def __init__(self, events, stop_event, override_queue, settings, rom_path):
        self.events = events
        self.stop_event = stop_event
        self.override_queue = override_queue
        self.settings = settings
        self.rom_path = rom_path
        self.env = None
        self.recorded_frames = []
        self.recording_started = time.time()
        self.last_override = None
        self.client = OllamaClient(
            settings["ollama_url"], settings["model"], settings["timeout"]
        )
        self.previous_action = "None yet"
        self.previous_observation = "No prior observation"

    def emit(self, kind, data):
        self.events.put((kind, data))

    def log(self, message):
        self.emit("log", message)

    def record_frame(self, frame):
        # Store compact indexed frames so long sessions use less RAM.
        image = Image.fromarray(frame).convert("RGB")
        if image.size != (256, 240):
            raise RuntimeError(f"Unexpected recorded frame size {image.size}; expected 256x240.")
        self.recorded_frames.append(
            image.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
        )

    def load_emulator(self):
        from nes_py.nes_env import NESEnv
        from nes_py.wrappers import JoypadSpace

        base_env = NESEnv(self.rom_path, render_mode="rgb_array")
        self.env = JoypadSpace(base_env, ACTIONS)
        reset_result = self.env.reset()
        frame = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        self.record_frame(frame)
        return frame

    def take_override(self):
        # Keep only the newest button press if several arrive between AI turns.
        latest = None
        while True:
            try:
                latest = self.override_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def advance(self, action_index, frames):
        frame = None
        for _ in range(frames):
            if self.stop_event.is_set():
                break
            step_result = self.env.step(action_index)
            # nes-py commonly uses the classic Gym 4-item API, while newer
            # wrappers may expose Gymnasium's 5-item API.
            if not isinstance(step_result, tuple):
                raise RuntimeError(
                    f"Unexpected emulator step result: {type(step_result).__name__}"
                )
            if len(step_result) == 5:
                frame, reward, terminated, truncated, info = step_result
                episode_done = bool(terminated or truncated)
            elif len(step_result) == 4:
                frame, reward, done, info = step_result
                episode_done = bool(done)
            else:
                raise RuntimeError(
                    f"Unexpected emulator step result length: {len(step_result)}"
                )
            self.record_frame(frame)
            if episode_done:
                self.log("Episode ended; resetting the emulator.")
                reset_result = self.env.reset()
                frame = reset_result[0] if isinstance(reset_result, tuple) else reset_result
                self.record_frame(frame)
                break
        return frame if frame is not None else self.env.render()

    def save_recording(self):
        if not self.recorded_frames:
            self.log("No emulator frames were recorded; no GIF was created.")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.recording_started))
        output = Path(self.rom_path).resolve().parent / f"Mario_AI_recording_{stamp}.gif"
        try:
            first, *rest = self.recorded_frames
            first.save(
                output,
                format="GIF",
                save_all=True,
                append_images=rest,
                duration=([20, 20, 10] * ((len(self.recorded_frames) + 2) // 3))[:len(self.recorded_frames)],
                loop=0,
                optimize=False,
                disposal=2,
            )
            self.log(
                f"Saved {len(self.recorded_frames):,} recorded frames "
                f"({len(self.recorded_frames) / 60:.1f}s at approximately 60 GIF fps): {output}"
            )
            self.emit("recording_saved", str(output))
        except Exception as exc:
            self.log(f"Could not save GIF recording: {exc}")

    def run(self):
        try:
            self.log("Starting the built-in native C++ NES emulator…")
            self.emit("status", "Loading emulator and ROM…")
            frame = self.load_emulator()
            self.emit("frame", frame)
            self.log(f"ROM loaded: {Path(self.rom_path).name}")
            self.log("AI input is native 256×240 RGB. Only the on-screen preview is enlarged.")
            self.emit("status", "Checking local Ollama…")
            model_names = self.client.test()
            if model_names and self.settings["model"] not in model_names:
                self.log(
                    f'Warning: model tag "{self.settings["model"]}" was not listed by Ollama. '
                    "Check the tag reported by ollama list."
                )
            else:
                self.log("Ollama connection successful.")

            while not self.stop_event.is_set():
                image_b64, _ = encode_native_png(self.env.render())
                self.emit("status", "Moondream is analysing the native 256×240 frame…")
                started = time.perf_counter()
                result = self.client.decide(
                    image_b64, self.previous_action, self.previous_observation
                )
                inference_seconds = time.perf_counter() - started

                raw_response = result.pop("_raw_response", "")
                self.log("Ollama raw response: " + str(raw_response)[:500])
                action_name = str(result.get("action", "NOOP")).strip().upper()
                if action_name not in ACTION_INDEX:
                    self.log(f"Unknown action {action_name!r}; using NOOP.")
                    action_name = "NOOP"
                override = self.take_override()
                if override is not None:
                    action_name = override
                    self.last_override = action_name
                    self.log(f"MANUAL OVERRIDE: {action_name} (replacing AI choice).")
                    self.emit("status", f"Manual override queued: {action_name}")
                try:
                    frame_count = int(result.get("frames", self.settings["default_frames"]))
                except (TypeError, ValueError):
                    frame_count = self.settings["default_frames"]
                frame_count = max(4, min(24, frame_count))
                observation = str(result.get("observation", "No observation provided"))
                goal = str(result.get("goal", ""))
                self.previous_action = f"{action_name} for {frame_count} frames"
                self.previous_observation = observation[:260]

                self.emit("decision", {
                    "observation": observation,
                    "goal": goal,
                    "action": action_name,
                    "frames": frame_count,
                    "inference": inference_seconds,
                    "image_bytes": len(base64.b64decode(image_b64)),
                })
                self.log(
                    f"Moondream: {action_name} × {frame_count} frames "
                    f"({inference_seconds:.2f}s inference)"
                )
                frame = self.advance(ACTION_INDEX[action_name], frame_count)
                # SMB jump is edge/hold sensitive: release all buttons briefly so a
                # consecutive jump action can trigger another jump.
                if not self.stop_event.is_set():
                    frame = self.advance(ACTION_INDEX["NOOP"], RELEASE_FRAMES)
                self.emit("frame", frame)
                if self.settings["delay"] > 0:
                    self.stop_event.wait(self.settings["delay"])

        except Exception as exc:
            import traceback
            self.log("ERROR: " + str(exc))
            for line in traceback.format_exc().strip().splitlines()[-8:]:
                self.log("  " + line)
            self.emit("status", "Stopped because of an error")
        finally:
            if self.env is not None:
                try:
                    self.env.close()
                except Exception:
                    pass
            self.emit("status", "Saving GIF recording…")
            self.save_recording()
            self.emit("finished", None)


class MarioApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_NAME)
        self.root.geometry("1000x820")
        self.root.minsize(850, 680)
        self.events = queue.Queue()
        self.override_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread = None
        self.rom_path = None
        self.preview_photo = None

        self.url_var = tk.StringVar(value=DEFAULT_OLLAMA_URL)
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.timeout_var = tk.StringVar(value="120")
        self.frames_var = tk.StringVar(value="12")
        self.delay_var = tk.StringVar(value="0.15")
        self.status_var = tk.StringVar(value="Load a legally obtained .nes ROM to begin.")
        self.rom_var = tk.StringVar(value="No ROM selected")
        self.observation_var = tk.StringVar(value="Waiting for the first AI observation.")
        self.goal_var = tk.StringVar(value="—")
        self.action_var = tk.StringVar(value="—")
        self.speed_var = tk.StringVar(value="—")

        self.build_ui()
        self.root.after(80, self.poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def build_ui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        title_row = ttk.Frame(outer)
        title_row.pack(fill="x")
        ttk.Label(title_row, text="AI Plays Mario", font=("Segoe UI", 21, "bold")).pack(side="left")
        ttk.Label(title_row, text="Moondream · Ollama · Built-in NES emulator",
                  foreground="#666").pack(side="left", padx=14)

        rom_box = ttk.LabelFrame(outer, text="Game ROM", padding=9)
        rom_box.pack(fill="x", pady=(12, 7))
        ttk.Button(rom_box, text="Load ROM…", command=self.choose_rom).pack(side="left")
        ttk.Label(rom_box, textvariable=self.rom_var).pack(side="left", padx=10)

        config = ttk.LabelFrame(outer, text="AI settings", padding=9)
        config.pack(fill="x", pady=7)
        self.field(config, "Ollama URL", self.url_var, 0, 0, 29)
        self.field(config, "Model tag", self.model_var, 0, 2, 22)
        self.field(config, "Timeout (s)", self.timeout_var, 1, 0, 9)
        self.field(config, "Default frames/action", self.frames_var, 1, 2, 9)
        self.field(config, "Delay after action (s)", self.delay_var, 1, 4, 9)

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=7)
        self.start_button = ttk.Button(buttons, text="Start AI", command=self.start_ai)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop + Save GIF", command=self.stop_ai, state="disabled")
        self.stop_button.pack(side="left", padx=7)
        ttk.Button(buttons, text="Test Ollama", command=self.test_ollama).pack(side="left")
        ttk.Label(buttons, textvariable=self.status_var, foreground="#245b91").pack(side="left", padx=14)

        manual = ttk.LabelFrame(outer, text="Manual action override · applies after the current AI request", padding=7)
        manual.pack(fill="x", pady=(0, 7))
        self.override_buttons = []
        for label, action in [
            ("START", "START"), ("RIGHT", "RIGHT"), ("RIGHT + JUMP", "RIGHT_JUMP"),
            ("RIGHT + RUN", "RIGHT_RUN"), ("RIGHT + JUMP + RUN", "RIGHT_JUMP_RUN"),
            ("LEFT", "LEFT"), ("JUMP", "JUMP"), ("RUN", "RUN"), ("NO INPUT", "NOOP"),
        ]:
            button = ttk.Button(manual, text=label,
                                command=lambda a=action: self.queue_override(a))
            button.pack(side="left", padx=2, pady=2)
            self.override_buttons.append(button)

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True, pady=(5, 0))
        game = ttk.LabelFrame(body, text="Built-in NES emulator · native 256×240", padding=8)
        game.pack(side="left", fill="both", expand=True, padx=(0, 7))
        self.game_view = ttk.Label(game, text="Load a ROM to show the game", anchor="center")
        self.game_view.pack(fill="both", expand=True)

        info = ttk.LabelFrame(body, text="Moondream", padding=9, width=255)
        info.pack(side="right", fill="y")
        info.pack_propagate(False)
        self.info_section(info, "Observation", self.observation_var)
        self.info_section(info, "Immediate goal", self.goal_var)
        self.info_section(info, "Chosen action", self.action_var)
        self.info_section(info, "Performance", self.speed_var)
        ttk.Label(
            info,
            text="AI receives native 256×240 PNG frames. Manual overrides are applied after the current Ollama request.",
            wraplength=225, foreground="#666"
        ).pack(anchor="w", pady=(18, 0))

        log_frame = ttk.LabelFrame(outer, text="Activity log", padding=6)
        log_frame.pack(fill="both", expand=True, pady=(9, 0))
        log_body = ttk.Frame(log_frame)
        log_body.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            log_body, height=10, wrap="word", state="disabled",
            font=("Consolas", 9), undo=False
        )
        log_scroll = ttk.Scrollbar(log_body, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        log_controls = ttk.Frame(log_frame)
        log_controls.pack(fill="x", pady=(4, 0))
        ttk.Button(log_controls, text="Copy log", command=self.copy_log).pack(side="right")
        ttk.Button(log_controls, text="Clear log", command=self.clear_log).pack(side="right", padx=(0, 6))
        ttk.Label(
            outer,
            text="Stop the AI before changing the ROM or closing the application. ROM files are not included.",
            foreground="#666"
        ).pack(anchor="w", pady=(7, 0))

    @staticmethod
    def field(parent, label, variable, row, col, width):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 5), pady=4)
        ttk.Entry(parent, textvariable=variable, width=width).grid(
            row=row, column=col + 1, sticky="w", padx=(0, 14), pady=4
        )

    @staticmethod
    def info_section(parent, heading, variable):
        ttk.Label(parent, text=heading + ":", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(parent, textvariable=variable, wraplength=225, justify="left").pack(
            anchor="w", pady=(2, 12)
        )

    def append_log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", time.strftime("[%H:%M:%S] ") + message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def copy_log(self):
        content = self.log_text.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status_var.set("Activity log copied to clipboard.")

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def choose_rom(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showwarning("Emulator running", "Stop the AI before changing the ROM.")
            return
        path = filedialog.askopenfilename(
            title="Select your legally obtained NES ROM",
            filetypes=[("NES ROM", "*.nes"), ("All files", "*.*")]
        )
        if path:
            self.rom_path = path
            self.rom_var.set(Path(path).name)
            self.status_var.set("ROM selected. Ready to start.")

    def read_settings(self):
        try:
            timeout = int(self.timeout_var.get())
            default_frames = int(self.frames_var.get())
            delay = float(self.delay_var.get())
            if timeout < 5 or default_frames < 4 or delay < 0:
                raise ValueError
        except ValueError:
            raise ValueError("Timeout must be at least 5, frames at least 4, and delay 0 or greater.")
        if not self.model_var.get().strip():
            raise ValueError("Enter the Ollama model tag.")
        return {
            "ollama_url": self.url_var.get().strip(),
            "model": self.model_var.get().strip(),
            "timeout": timeout,
            "default_frames": max(4, min(24, default_frames)),
            "delay": delay,
        }

    def start_ai(self):
        if not self.rom_path:
            messagebox.showinfo("Select a ROM", "Click Load ROM and select your .nes file first.")
            return
        if self.worker_thread and self.worker_thread.is_alive():
            return
        try:
            settings = self.read_settings()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        self.stop_event.clear()
        while not self.override_queue.empty():
            try:
                self.override_queue.get_nowait()
            except queue.Empty:
                break
        worker = EmulatorWorker(
            self.events, self.stop_event, self.override_queue, settings, self.rom_path
        )
        self.worker_thread = threading.Thread(target=worker.run, daemon=True)
        self.worker_thread.start()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set("Starting…")

    def queue_override(self, action):
        if not self.worker_thread or not self.worker_thread.is_alive():
            self.append_log("Start the emulator before sending a manual override.")
            return
        self.override_queue.put(action)
        self.status_var.set(f"Manual override queued: {action}")
        self.append_log(
            f"Queued manual override: {action}. It takes effect after the current Ollama response."
        )

    def stop_ai(self):
        self.stop_event.set()
        self.stop_button.configure(state="disabled")
        self.status_var.set("Stopping; recording will be saved as a GIF…")

    def test_ollama(self):
        try:
            settings = self.read_settings()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        def run_test():
            try:
                client = OllamaClient(settings["ollama_url"], settings["model"], settings["timeout"])
                names = client.test()
                self.events.put(("log", "Ollama is reachable. Installed models: " + (", ".join(names) or "(none listed)")))
                if names and settings["model"] not in names:
                    self.events.put(("log", f'Warning: "{settings["model"]}" is not an exact installed tag.'))
                self.events.put(("status", "Ollama connection OK"))
            except Exception as exc:
                self.events.put(("log", "Ollama test failed: " + str(exc)))
                self.events.put(("status", "Ollama connection failed"))

        threading.Thread(target=run_test, daemon=True).start()

    def show_frame(self, frame):
        # This resize is strictly for display. The AI path uses the raw frame.
        image = Image.fromarray(frame)
        image = image.resize((640, 600), Image.Resampling.NEAREST)
        self.preview_photo = ImageTk.PhotoImage(image)
        self.game_view.configure(image=self.preview_photo, text="")

    def poll_events(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "log":
                    self.append_log(data)
                elif kind == "status":
                    self.status_var.set(data)
                elif kind == "frame":
                    self.show_frame(data)
                elif kind == "decision":
                    self.observation_var.set(data["observation"])
                    self.goal_var.set(data["goal"])
                    self.action_var.set(f'{data["action"]} · {data["frames"]} frames')
                    self.speed_var.set(
                        f'{data["inference"]:.2f}s inference · {data["image_bytes"]:,} byte PNG'
                    )
                elif kind == "finished":
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    if self.status_var.get() != "Stopped because of an error":
                        self.status_var.set("Stopped")
        except queue.Empty:
            pass
        self.root.after(80, self.poll_events)

    def close(self):
        self.stop_event.set()
        self.root.after(200, self.root.destroy)


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    MarioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
