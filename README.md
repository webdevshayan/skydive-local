# Skydive

**Instant, fully local computer use — one shortcut, zero settings, zero cloud.**

Skydive is an open-source take on OpenAI's Skydive that runs **entirely on your
machine** (inspired by [Valen-Team/open-skydive](https://github.com/Valen-Team/open-skydive),
built on the Blink engine's proven local stack). There is no settings window,
no account, no API key, no model picker — install it and press one shortcut.

## First run (and every run)

1. Install `Skydive_0.1.0_x64-setup.exe` (everything is bundled — engine,
   models, voice pack — so nothing downloads after install).
2. Skydive starts with its **bar** at the top of your screen.
3. **Alt+Space** toggles the bar from anywhere. That's the only shortcut to learn.

The bar has exactly three inputs:

- **Type** a command and press Enter.
- **Click the mic** and **speak live** — the bundled whisper.cpp transcribes
  your speech locally and a finished utterance runs as the command.
- **➤ (Enter)** — send.

Esc stops the current run. Esc ×2 hides the bar (Alt+Space brings it back).
Moving your mouse mid-run yields control to you instantly. Irreversible
actions (e.g. deleting files) confirm inline, right inside the bar — no
separate dialogs.

## SkyDive architecture — streams, not screenshots

Classic computer-use agents loop screenshot → send → one action → new
screenshot. Skydive streams:

- **Live video** — the screen is captured continuously into a small in-memory
  ring (~2 MB fixed); every decision round reads the freshest frame, and the
  VLM grounder always grounds against a frame captured at the moment of the
  call. The model acts on a live view of the machine.
- **Live audio** — the mic streams while you're listening; VAD segments your
  speech, whisper.cpp transcribes locally, utterances become commands.
- **Continuous model lane** — the local planner loops
  observe → plan → act → re-observe → plan → act … until it declares `done`
  (up to 12 rounds), instead of firing one batched plan and stopping.

All of it is local: the bundled llama.cpp engine runs the core fleet
(**Qwen3-0.6B** decision, **Qwen2.5-0.5B** tools expert, **SmolVLM-500M**
vision grounder — all Apache-2.0) on `127.0.0.1` with a per-session auth
token and 127.0.0.1-only binds. Voice is bundled **whisper.cpp** (`base.en`
quantized). Nothing leaves the machine.

## UI surface = 1 window

No panel, no orb, no settings app, no models tab. One pill-shaped bar:

```
[ ● ] [ type a command…            ] [🎙] [➤]
       confirm | Do it | Cancel            <- inline gate, only when needed
       act: opened notepad                 <- live status line
       ----- ---- --- -----                <- action strip
```

Idle cost is near zero: no full-screen overlay, no render loops — the live
video lane is one small JPEG per 500 ms into a fixed ring, and every bar
animation is compositor-only CSS.

## Building from source

```bash
git clone https://github.com/webdevshayan/skydive-local
cd skydive-local
cargo check --workspace          # core crates + the Tauri bar app
```

CI (`.github/workflows/release.yml`) fetches the llama.cpp engine, the
whisper.cpp binary + model, and the core fleet GGUFs, bundles them as Tauri
resources, builds the NSIS installer, then **verifies the release for real**:
installs it on a clean Windows runner, launches the app, asserts the process
is alive, the startup log reaches `setup: complete`, a window renders, and
the bundled engine + models shipped.

## Safety

- Every plan step passes the heuristic safety judge; irreversible classes
  require inline confirmation.
- Moving your physical mouse cancels the run and expires pending gates.
- Esc stops instantly. Nothing is executed without the ladder's gate.
- Fleet servers bind `127.0.0.1` only and require a per-session bearer token.

MIT license.
