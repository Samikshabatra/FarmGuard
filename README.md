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
 │ Streamlit dashboard, Telegram │  JSON line │ LED siren (GPIO2), touch=PIR    │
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
| Farmhouse gateway | Laptop dashboard (`dashboard/app.py`) |
