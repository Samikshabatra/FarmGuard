# FarmGuard: elephants in the crop field at midnight

A TinyML camera-trap brain that recognises crop-raiding animals (elephants first, then deer) and
warns the farmer before the damage starts. The model is an INT8 MobileNetV1 (alpha 0.25,
112x112 grayscale, 301 KB) that runs **on a plain ESP32-WROOM-32 DevKit**. That board has no
camera, so the laptop (or a phone) plays the camera and the PIR sensor.

**Current model (`configs/current.yaml`, INT8, validation split):**

| Accuracy | Macro recall | Elephant | Deer | False alarms (per frame) | Size | ESP32 latency |
|---|---|---|---|---|---|---|
| 0.753 | 0.772 | 0.78 | 0.71 | 0.069 | 301 KB | 589 ms |

Four classes: elephant, deer, human, empty. Full history, failure cases and how it got from 0.62
to 0.75 are under [Results](#results). The test split has not been used yet.

```
 LAPTOP ("camera + PIR")                      ESP32 DevKit ("edge brain")
 ┌───────────────────────────────┐   USB      ┌─────────────────────────────────┐
 │ LILA replay / webcam / phone  │  serial    │ 112x112 gray frame -> INT8 LUT  │
 │ motion gate (frame diff)      │──────────► │ TFLite Micro MobileNet          │
 │ resize -> 112x112 gray        │ ◄───────── │ 2-of-3 vote, per-class cooldown │
 │ Web dashboard, Telegram       │  JSON line │ LED siren (GPIO2), touch=PIR    │
 └───────────────────────────────┘            │ WiFi -> Telegram (optional)     │
                                              └─────────────────────────────────┘
```

| Real camera trap | This build |
|---|---|
| Night IR camera | LILA night sequences replayed, laptop webcam, or phone via IP Webcam |
| PIR sensor | Laptop motion gate, or touch the jumper wire on **GPIO4** |
| Edge MCU | **Your ESP32** runs the real INT8 model and makes the decision |
| Siren / strobe | Onboard blue LED (fast blink = elephant, slow = deer) + laptop siren |
| LoRa / GSM | ESP32 WiFi -> Telegram message; laptop sends the photo |
| Farmhouse gateway | Laptop dashboard (`dashboard/serve.py`, http://localhost:8501) |

## Classes and alert policy (configs/current.yaml)

| Class | Alert | Threshold |
|---|---|---|
| elephant | 3 critical (fast LED, 7 s siren) | 0.50 |
| deer | 2 warning (slow LED, 5 s siren) | 0.50 |
| human | 1 log only | 0.70 |
| empty | 0 ignore | 0.70 |

An alert needs 2 of the last 3 frames to agree. Each class then has a 10-minute cooldown. The
firmware (`decide()`) and the simulator (`AlertPolicy`) apply exactly the same rules.

The first models (`configs/baseline.yaml`, 6 classes: elephant, wild boar, deer/antelope, primate,
other animal, empty) had no `human` class: LILA removes photos of people for privacy (their URLs return 404). The
human taxonomy rules still run so people are not mislabelled as `primate`; those rows are dropped.

### What the trial run showed
The first LILA run learned camera style more than animals. `other_animal` comes largely from one
fisheye New Zealand dataset, and boar and primates share SWG forest cameras (boar recall 0.01,
mostly predicted primate). Animals are also often only a few pixels wide in a 96x96 full frame.

### What the full baseline showed
- Restricting to datasets that contain crop raiders, and matching the empty/other_animal dataset
  mix, plus 8x more data: float val macro recall 0.35 -> 0.43, elephant 0.31 -> 0.64.
- INT8 costs a lot here: float/INT8 top-1 agreement is only ~0.80, and elephant recall drops to
  0.49. The TFLite quantization debugger shows the error spread over the whole network (keeping
  the 4 worst layers in float only reaches 0.85 agreement), so the next fix is
  quantization-aware training, not selective float layers. 1500 vs 400 calibration frames: no change.
- Event level (what the farmer sees): `scripts/build_events.py` fetches every frame of 1,200 val
  sequences (200 per class, 977 with a full 3-frame burst). Replayed with
  `simulate.py --event-set --events 0`, default policy (elephant 0.50, others 0.70, 2 of 3):

  | Model | Elephant visits alerted | ...at night | Crop-raider visits alerted | False alarms (calm visits) |
  |---|---|---|---|---|
  | float | 0.44 | 0.29 | 0.23 | 0.085 |
  | INT8, 96x96 | 0.34 | 0.17 | 0.18 | 0.055 |
  | INT8, 128x128 input (`configs/res128.yaml`) | 0.34 | 0.26 | 0.18 | 0.045 |
  | INT8, 128x128, elephant-first checkpoint (`configs/res128_elephant.yaml`) | 0.46 | 0.31 | 0.19 | 0.062 |
  | INT8, 112x112, elephant-first (`configs/res112_elephant.yaml`), laptop | 0.34 | 0.29 | 0.12 | 0.028 |
  | same model **running on the ESP32** (ESP-NN, 589 ms/frame, all 3,600 frames over serial) | 0.33 | 0.29 | 0.11 | 0.030 |

  | INT8, 7 classes with **human** (`configs/res112_human.yaml`, elephant 0.60, boar/deer/monkey 0.50; on the board until 2026-12-05), laptop | 0.41 | 0.31 | 0.23 | 0.062 |

  On the board, 2 of the 199 elephant visits and 1 of the 400 calm visits get a different
  alert than on the laptop; every other visit matches.

  Lowering thresholds trades catches for false alarms (INT8, elephant threshold 0.30: elephant
  0.45, false alarms 0.085). The model, not the policy, is the limit.
- 128x128 input: same overall elephant catch, but better at night (elephant visits 0.26 vs
  0.17; all crop raiders 0.21 vs 0.14), fewer false alarms, and a smaller INT8 loss (float/INT8
  agreement 0.85 vs 0.80). Same 301 KB weights; activations ~96 KB vs ~54 KB, inside the 140 KB
  arena. At elephant threshold 0.30: elephant 0.42, night 0.34, false alarms 0.058. This is the
  best-macro-recall checkpoint passed over epochs with much higher elephant recall.
- Elephant-first checkpoint (`train.checkpoint_score`: 0.5 elephant recall + 0.5 macro recall -
  false alarm rate): same training run, epoch 11 instead of the last-best macro epoch. Elephant
  visits alerted 0.34 -> 0.46, elephant frames at night 0.35 -> 0.58, for false alarms 0.045 ->
  0.062 and weaker boar frames (0.44 -> 0.25). Elephants are the priority, so this is the model
  in `model_data.h` now.

## Setup (Windows)

```powershell
uv sync --all-extras --python-preference only-system
```

On this PC, Windows Application Control blocks some unsigned DLLs: pandas 3.x, black, mypy and
TFLite's calibration wrapper. Because of that:
- pandas is pinned to 2.2.
- Formatting uses `ruff format`.
- Run tools as `.venv\Scripts\python.exe -m ...` (the uv-generated `.exe` shims are blocked too).
- INT8 quantization runs in WSL automatically. One-time setup: `wsl -d Ubuntu -e bash scripts/setup_wsl.sh`

Optional GPU training (RTX 5060 here):
- Windows TensorFlow has no GPU support, and TF 2.20 has no kernels for Blackwell (sm_120)
  GPUs, even in WSL. Every GPU op fails with `CUDA_ERROR_INVALID_HANDLE`.
- `train.py --gpu` re-runs training in WSL with Keras's PyTorch backend instead. PyTorch cu128
  supports sm_120.
- One-time setup:
  `wsl -d Ubuntu -e bash -lc '~/.local/bin/uv pip install --python ~/.farmguard-tf/bin/python --index-url https://download.pytorch.org/whl/cu128 torch'`.
- Checked so far: PyTorch 2.11 trains a Keras MobileNet on `cuda:0`. No full experiment has
  been trained this way yet; `configs/res112_elephant_gpu.yaml` is ready for the first one.
  It writes separate outputs, so it can't overwrite the firmware model.
- The `.keras` checkpoint does not depend on the backend, and export still runs on
  TensorFlow (CPU).

## Pipeline

```powershell
# 1. LILA index (~870 MB download) -> balanced, class-mapped index
.venv\Scripts\python.exe scripts\build_index.py --config configs\baseline.yaml --download
# 2. Images -> 256x192 grayscale cache (~10 KB each, resumable)
.venv\Scripts\python.exe scripts\download_images.py --config configs\baseline.yaml
# 3. Night flags, location split, 96x96 arrays
.venv\Scripts\python.exe scripts\prepare_dataset.py --config configs\baseline.yaml
# 4. Train (best checkpoint by val macro recall)
.venv\Scripts\python.exe scripts\train.py --config configs\baseline.yaml
# 5. INT8 export + float-vs-int8 check + firmware/farmguard_esp32/model_data.h
.venv\Scripts\python.exe scripts\export.py --config configs\baseline.yaml
# 6. Report on val (test only once, at the very end)
.venv\Scripts\python.exe scripts\evaluate.py --config configs\baseline.yaml --split val
```

Event-level check (whole camera-trap bursts from the val split):
`build_events.py --config configs/baseline.yaml`, then
`simulate.py --config configs/baseline.yaml --event-set --events 0 --quiet`.

Smoke run without LILA (synthetic shapes, about 3 minutes):
`prepare_dataset.py --config configs\smoke.yaml --synthetic`, then `train.py`, `export.py` and
`simulate.py` with `configs\smoke.yaml`.

### Data rules
- **Split by camera location**, never randomly. Frames from one camera share background and
  often the same animal, so a random split leaks.
- **Night flag:** a timestamp between 19:00 and 06:00, or a grayscale (IR) frame if there is no timestamp.
- **Per-class cap and per-location cap**, chosen by deterministic hash sampling, so the same
  config always gives the same dataset.

## Flash the ESP32

### Measured on the ESP32-WROOM-32 (2026-12-04)
- The biggest single RAM block is ~110 KB (106,480 B arena after a 4 KB margin); static .bss
  space is smaller still. `res128_elephant` needs ~125 KB and fails `AllocateTensors`, so the
  firmware runs `res112_elephant`: arena used 102,316 B, ~175 KB heap left for WiFi.
- **With ESP-NN kernels: 589 ms per frame.** With TFLite Micro reference kernels
  (`TensorFlowLite_ESP32` 1.0.0 or `tflm_esp32` 1.0.0) it was 6,496 ms, so ESP-NN is 11x faster.
  No Arduino library ships ESP-NN for the plain ESP32 (`tflm_esp32` 2.0.0 is an ESP32-S3-only
  binary), so `scripts/build_espnn_library.py` assembles one from Espressif's sources.
- ESP-NN also matches the laptop better: max probability gap 0.06 (reference kernels: 0.2),
  alert agreement 26 of 26 frames, top class 23 of 26. The old gap came from TFLite Micro's
  reference kernels; desktop TFLite's reference kernels show the same gap.
- ESP-NN's MAC16 assembly kernels (`CONFIG_NN_ESP32_MAC16`) need ~12 KB more scratch than the
  board has free at 112 px, so `build_opt.h` uses ESP-NN's generic optimized C kernels instead.

`model_data.h` holds whichever model was exported last (now `res112_kd_qat`, 4 classes). To switch back to 96 px,
re-run `export.py --config configs/baseline.yaml`.

1. Build the TFLM + ESP-NN Arduino library once (outside this project for the clones):
   ```powershell
   git clone --depth 1 https://github.com/espressif/esp-nn.git $HOME\esp-src\esp-nn
   git clone --depth 1 https://github.com/espressif/esp-tflite-micro.git $HOME\esp-src\esp-tflite-micro
   .venv\Scripts\python.exe -I scripts\build_espnn_library.py --esp-nn $HOME\esp-src\esp-nn --tflm $HOME\esp-src\esp-tflite-micro
   ```
   This writes `Documents\Arduino\libraries\farmguard_tflm_espnn` (tested with esp-nn 1.6.0,
   esp-tflite-micro 1.4.4). Compile flags live in `firmware/farmguard_esp32/build_opt.h`.
2. Arduino IDE: board **ESP32 Dev Module**, esp32 core 2.0.x (tested 2.0.10).
3. Run `export.py` so that `firmware/farmguard_esp32/model_data.h` exists.
4. Optional: copy `secrets.example.h` to `secrets.h`, then fill in 2.4 GHz WiFi and a Telegram bot token.
5. Open `firmware/farmguard_esp32/farmguard_esp32.ino` and upload. In Serial Monitor at 921600 baud,
   the board prints `{"t":"ready","arena_used":...}`.

CLI alternative (`--clean` is needed after editing `build_opt.h`; the build cache ignores it):
```powershell
& "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --clean --fqbn esp32:esp32:esp32 --upload -p COM5 firmware\farmguard_esp32
```

## Simulate

**One command for the whole live demo** (board + webcam + dashboard + phone slideshow):

```powershell
.venv\Scripts\python.exe scripts\start_demo.py
```

It always uses the model behind `configs/current.yaml` (now `res112_kd_qat`), which is also the
default of `simulate.py`. The board reports its model name and id at start-up, and `simulate.py`
stops if that is not the same model. Live view http://localhost:8766, dashboard
http://localhost:8501, slideshow port 8765. Older models are kept in `models/archive/`; move a
model's files back to `models/` to use its config again.

```powershell
# laptop only (no board): replay held-out sequences through the INT8 model
.venv\Scripts\python.exe scripts\simulate.py --backend local --split val
# hardware-in-the-loop: the ESP32 does inference + decision
.venv\Scripts\python.exe scripts\simulate.py --backend serial --port COM5 --split val
# live: phone camera (IP Webcam app) -> laptop -> ESP32 -> LED + Telegram
.venv\Scripts\python.exe scripts\simulate.py --backend serial --port COM5 --source camera --camera http://PHONE_IP:8080/video --live --events 0
# board-triggered: touch the GPIO4 wire, the laptop captures a burst
.venv\Scripts\python.exe scripts\simulate.py --backend serial --port COM5 --source camera --camera http://PHONE_IP:8080/video --trigger board
# dashboard on its own
.venv\Scripts\python.exe dashboard\serve.py
```

### Dashboard

Plain HTML, CSS and JavaScript in `dashboard/web/`, served by `src/farmguard/edge/console.py`
(Python standard library). It only listens on this computer, because the photos come from your camera.

- **Monitor**: live video at the camera's frame rate, the open warning, recent events, and the
  day's frames, events, warnings and latency. **Acknowledge** closes a warning and stops the laptop siren.
- **Events**: every camera event with its photo, by day and animal. Open one to see the three votes,
  save it, or answer "What was really there?".
- **Analytics**: visits per day and per hour, and how often the model was right in the events you checked.

Field, camera and initials come from `configs/site.yaml`. Notes are stored next to each run in
`runs/live/<session>/notes.json`. The dashboard shows today and yesterday (`history_days`); older
runs stay on disk. Replay benchmarks are left out of the event list.

Live demo tips:
- The phone and the laptop must be on the same WiFi.
- In IP Webcam, tap "Start server" and use the `http://...:8080` address it shows, plus `/video`.
- The motion gate plays the PIR: anything that changes the scene starts a 3-frame burst.
- Point the phone at photos on a screen. `scripts/make_demo_slideshow.py` writes
  `runs/demo_slideshow/index.html`: val photos (never test), kept only if the INT8 model alerts
  on that single photo by itself (each slide is one photo), one slide every 10 s; open it full
  screen (F11). Rebuild it whenever the firmware model changes
  (`--config configs/res112_kd_qat.yaml --per-class 4 --clear`; `--clear` takes the animal slides
  from clear iNaturalist/COCO photos). Current set: 12 slides; on the board all 8 animal slides
  alert (elephant p 0.79-0.99, deer 0.60-1.00) and no empty slide raises a warning. With only the laptop
  webcam, serve that folder (`python -m http.server 8765 --directory runs/demo_slideshow`)
  and open it on a phone held up to the webcam.
- Photo held up to a webcam: the animal must fill most of what the model sees, as in a real
  camera trap. Full-frame, a photo on a phone screen is a small patch among hands and room, and
  res112_human (correctly) calls it empty or human. Run with `--roi 0.6` and hold the phone
  sideways so the photo fills the green guide box: the model sees only that box.
- After motion, the camera waits for a still picture (`edge.camera_still_s`, at most
  `camera_settle_max_s`; the live view says "hold still") before the 3-frame burst. Without it,
  bursts caught the phone mid-move (one frame elephant, the next a hand), the 2-of-3 vote failed,
  and neither the LED nor the siren fired. Hold the photo still in the box for about 2 s.
- Smooth video with the board's verdict drawn on top: http://localhost:8766 (the simulator
  serves it; `--view-port 0` turns it off).
- Laptop siren on warning/critical alerts (camera source and `--live`; `--no-siren` mutes it):
  elephant = 7 s continuous wail, boar/deer/monkey = 5 s two-tone hi-lo (`edge.siren_seconds`).
  Turn the laptop volume up: the sound files are full scale, the system volume is the limit.
  Human alerts are log-only (alert level 1), so people never sound the siren.
  The simulator prints `siren: CRITICAL (elephant)` when it plays.

Laptop-side Telegram photos: set `FARMGUARD_TG_TOKEN` and `FARMGUARD_TG_CHAT`, then add `--live`.

## Results

| Run | Data | Val macro recall | Elephant recall | False alarms (per-frame) | INT8 size | ESP32 latency |
|---|---|---|---|---|---|---|
| smoke | synthetic shapes | 0.53 (int8) | 0.71 | 0.00 | 301 KB | not measured yet |
| baseline-trial | LILA, 350 train/class (500 downloaded) | 0.35 (int8) | 0.31 (night 0.16) | 0.11 | 301 KB | not measured yet |
| baseline | LILA, crop-raider datasets only, matched empty/other mix, 17.5k train | 0.41 (int8; float 0.43) | 0.49 int8 (float 0.64; night 0.36) | 0.055 | 301 KB | not measured yet |
| res128 | same data and split, 128x128 input | 0.47 (int8; float 0.47) | 0.51 int8 (night 0.35) | 0.062 | 301 KB, ~96 KB activations | not measured yet |
| res128_elephant (does not fit the board) | as res128, checkpoint by 0.5 elephant + 0.5 macro - false alarms | 0.44 (int8; float 0.45) | 0.67 int8 (night 0.58) | 0.068 | 301 KB, ~96 KB activations | not measured yet |
| res112_elephant | as res128_elephant at 112x112 | 0.43 (int8; float 0.43) | 0.52 int8 | 0.028 | 301 KB, arena 102,316 B on board | 589 ms/frame with ESP-NN (6.5 s with TFLM reference kernels) |
| res112_human (firmware until 2026-12-05) | + human class: 3,000 COCO people, 3,000 COCO people-free scenes as empty, 150+100 own webcam frames (train only); LILA split unchanged; trained on GPU | 0.48 int8 (7 classes; float 0.49) | 0.73 int8 (float 0.73) | 0.034 (elephant threshold 0.60) | 302 KB, arena 102,316 B on board | 589 ms/frame |
| res112_combo (firmware until 2026-12-14) | 4 classes (elephant, deer, human, empty): clear iNaturalist/COCO photos + LILA camera-trap frames, synthetic night; boar/monkey dropped | 0.66 int8 (4 classes; float 0.66) | 0.72 int8 (float 0.70) | 0.071 | 301 KB, arena 102,284 B on board | 589 ms/frame |
| **res112_kd_qat (current firmware)** | same data, split and network as res112_combo; trained to convergence on GPU + distillation from a 224 px teacher + quantization-aware fine-tune | **0.77 int8** (float 0.77) | **0.78 int8** (float 0.76) | 0.069 (elephant/deer thresholds 0.50) | 301 KB, arena 102,284 B on board | 589 ms/frame |

**Human class (res112_human, INT8, val):** 82% of COCO people are labelled human and none
elephant; 1% of people-free COCO scenes are called elephant. Weak spot: real animals are still
pulled toward elephant (other_animal -> elephant 26%, deer -> elephant 25% per frame), which is
why the elephant threshold went up to 0.60. Boar/deer/monkey thresholds went down to 0.50
(live deer photos scored 0.35-0.54 and never alerted at 0.70); see the comments in the config. Board vs laptop on 30 visits: alerts agree on 76 of
79 frames, max probability gap 0.066.

**Deer experiments (2026-12-04, not adopted; res112_human stays on the board).** Live demo deer
(stock close-ups on a phone) were never recognised. The deer_antelope class turned out to be 39%
blue wildebeest plus savanna gazelles, with ~265 real deer in 2,798 training images.

| Model (INT8) | Change | Old val deer / boar / elephant / macro | Your 13 live deer frames | Your 9 live elephant frames |
|---|---|---|---|---|
| res112_human | (current firmware) | 0.27 / 0.35 / 0.73 / 0.48 | 0 deer | 6 elephant |
| res112_deer | + 3,797 LILA deer cameras (`scripts/fetch_lila_extra.py`), wildebeest train cap 400 | 0.16 / 0.30 / 0.72 / 0.49 | 0 deer (now "human") | 3 |
| res112_phone | + 2,400 phone-in-webcam composites (`scripts/make_composites.py`) | 0.14 / 0.19 / 0.64 / 0.44 | 0 deer | 4 |

res112_deer did learn real camera-trap deer (new deer val 0.06 -> 0.36), but nothing moved the
live phone deer. Read: deer is this model's weakest class even in its own domain (0.14-0.27
per frame), so a 220k-parameter, 112 px grayscale network that fits the ESP32's ~110 KB arena
has little room to spare, and training picks checkpoints for elephant. For the live demo, use
the slideshow's camera-trap deer, which alert on the board. Old val = the same LILA+COCO val
images for every model.

**4 classes from clear photos (2026-12-05, res112_clear; not adopted, see the combined model below).** Elephant, deer,
human, empty. Elephant and deer come only from clear, close photos: 3,200 iNaturalist deer
(chital, sambar, muntjac, nilgai, blackbuck, red/white-tailed/roe deer) and 2,000 iNaturalist +
1,695 COCO elephants, research grade, openly licensed, living animals, at most 10 per photographer
(`scripts/fetch_clear_photos.py`; license and photographer kept per photo). Synthetic night
(dark, grain, blur, flash fall-off) on 35% of training images. LILA empties keep their split;
photographers never span splits. INT8: accuracy 0.784 (float 0.789), 301 KB, same arena.
Same images for both models (`scripts/compare_models.py`, val only):

| Set | n | Old 7-class (firmware): accuracy / elephant / deer / empty | 4-class clear: accuracy / elephant / deer / empty |
|---|---|---|---|
| Clear photos | 2,534 | 0.49 / 0.30 / 0.11 / 0.62 | **0.78 / 0.76 / 0.78 / 0.80** |
| Live phone demo frames (hand-labelled) | 30 | 0.47 / 0.67 / 0.00 / 1.00 | **0.73 / 0.67 / 0.62 / 1.00** |
| Real camera trap, day | 2,130 | **0.49 / 0.74** / 0.21 / 0.55 | 0.36 / 0.14 / 0.17 / **0.89** |
| Real camera trap, night | 489 | **0.27 / 0.64** / 0.09 / 0.18 | 0.25 / 0.01 / 0.21 / **0.90** |

Clear photos teach what a clear elephant or deer looks like, and that is what a phone photo held
up to the webcam shows. They do not teach what a real camera trap sees: a dark, grainy, partly
hidden animal. Synthetic night is not enough; the model calls those frames empty.

**Combined: clear photos + camera-trap frames, 4 classes (res112_combo; firmware until 2026-12-14).**
Clear photos teach what the animal looks like; camera-trap frames (day and real night) teach
what it looks like to a trap. Training data: the clear photos above plus LILA elephants and
deer/antelope (incl. the extra real-deer cameras; wildebeest capped at 400 in train), LILA/COCO
empty, COCO/webcam human. Every image keeps the split it has in every earlier manifest (checked:
0 changes against the res112_human, res112_deer and res112_clear manifests), so no model is scored on another's training images.
INT8: accuracy 0.616 (float 0.617), elephant recall 0.72, 301 KB, arena 102,284 B, 589 ms/frame.
Board vs laptop on 64 val images: top-1 agrees 62/64, max probability gap 0.054.

| Set (val, INT8) | Old 7-class: acc / elephant / deer / empty | Clear only | **Combined** |
|---|---|---|---|
| Clear photos (2,534) | 0.49 / 0.30 / 0.11 / 0.62 | 0.78 / 0.76 / 0.78 / 0.80 | 0.69 / 0.70 / 0.59 / 0.68 |
| Camera trap, day (2,130) | 0.49 / 0.74 / 0.21 / 0.55 | 0.36 / 0.14 / 0.17 / 0.89 | **0.56 / 0.75 / 0.32 / 0.65** |
| Camera trap, night (489) | 0.27 / 0.64 / 0.09 / 0.18 | 0.25 / 0.01 / 0.21 / 0.90 | **0.51 / 0.63 / 0.39 / 0.69** |
| Live phone demo (30 frames) | 0.47 / 0.67 / 0.00 / 1.00 | 0.73 / 0.67 / 0.62 / 1.00 | 0.60 / 0.56 / 0.38 / 1.00 |

The combined model is the only one that is at least as good as the old one on every set, and it
nearly doubles night accuracy (0.27 -> 0.51: night deer 0.09 -> 0.39, night empty 0.18 -> 0.69,
night elephant kept at 0.63). The clear-only model is better on clear phone photos but
nearly blind to real camera traps. Boar and monkey are no longer modelled (they will be called
one of the four classes).

**Better training, distillation, QAT (2026-12-14, res112_kd_qat; current firmware).** Same
219k-parameter network, data and split as res112_combo, so RAM and latency do not change. The
old model was undertrained, not limited by quantization (float 0.617, INT8 0.616): early stopping
ended it after 10 fine-tune epochs, with training accuracy (0.63) still rising. Steps
(`scripts/train_torch.py`, PyTorch twin of the Keras model, 4 s per epoch instead of 42 s):

1. `res112_long`: up to 100 epochs, cosine learning rate, trainable BatchNorm, averaged weights.
2. `teacher_a75_224`: MobileNet alpha 0.75 at 224 px, 0.840 val accuracy. Laptop only.
3. `res112_kd`: the small network also learns the teacher's soft predictions.
4. `res112_kd_qat`: 20 epochs with INT8 rounding simulated during training.

| INT8, val | res112_combo | res112_long | res112_kd | **res112_kd_qat** | teacher (float, 224 px) |
|---|---|---|---|---|---|
| Accuracy (float) | 0.616 (0.617) | 0.740 (0.749) | 0.744 (0.753) | **0.753 (0.747)** | 0.840 |
| Elephant recall | 0.721 | 0.727 | 0.772 | **0.779** | 0.836 |
| Clear photos | 0.69 | **0.78** | 0.76 | 0.77 | |
| Camera trap, day | 0.56 | 0.70 | 0.72 | **0.73** | |
| Camera trap, night | 0.51 | 0.73 | 0.71 | **0.74** | |
| Live webcam 2026-12-04 (30 frames) | 0.60 | **0.67** | 0.63 | 0.60 | |
| Live webcam 2026-12-14 (34 frames) | 0.71 | 0.71 | 0.85 | **0.91** | |

Weak spots: deer on the older live frames (4 of 13; res112_long got 7), and night empty frames
(0.51, was 0.69). res112_long was rejected because it called a person in front of the webcam
"elephant" in 3 events of the 2026-12-14 run. The checkpoint, thresholds and the choice between
models were all made on val, so expect somewhat lower numbers on the untouched test split.
Thresholds come from `scripts/tune_thresholds.py`. Board vs laptop on 64 val frames: top-1 64/64,
max probability gap 0.031.

**Deer close-ups on a phone (2026-12-14, stopped before training finished).** The missed live deer
are close-ups on a hand-held phone, which the model calls human; training has no animal on a
phone. `configs/res112_phone2_base.yaml` builds such composites, with a teacher model keeping only
zooms that show the animal, and `teacher_phone2`, `res112_phone2_kd` and `res112_phone2_qat` are
the training steps. Not trained: live deer detection was judged good enough.

**Bigger-model test (2026-12-05, not adopted).** TFLM needs the activations in one contiguous
block, and the ESP32's free heap is split into ~110 KB regions, so the arena is capped near
106 KB whatever the model. Peak activations were estimated from layer shapes (calibrated on
res112_human: 102,160 B estimated vs 102,316 B measured on the board); only lower-resolution,
wider networks fit. Same data and split as res112_human, INT8, val:

| Model | Arena (est.) | Model size | Speed (est.) | Accuracy | Macro recall | Elephant recall | False alarms |
|---|---|---|---|---|---|---|---|
| res112_human (alpha 0.25, 112 px; firmware) | 102 KB | 302 KB | 589 ms | 0.506 | 0.480 | 0.727 | 0.060 |
| res80_a50 (alpha 0.5, 80 px) | 105 KB | 964 KB | ~1.1 s | 0.473 | 0.449 | 0.627 | 0.059 |
| res64_a75 (alpha 0.75, 64 px) | 102 KB | 2,009 KB | ~1.6 s | 0.487 | 0.481 | 0.647 | 0.061 |

Resolution matters more than width here: animals in camera-trap frames are small, and 3.8x to
8.3x the parameters did not make up for 80 or 64 px. Combinations that would help (alpha 0.5 at
96-112 px: est. 151-204 KB arena) need a board with PSRAM, such as an ESP32-S3 or WROVER module.

## Tests and lint

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```
