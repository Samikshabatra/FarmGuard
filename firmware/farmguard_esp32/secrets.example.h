// Copy to secrets.h (gitignored) and fill in to let the ESP32 send Telegram alerts itself.
// Leave WIFI_SSID empty to run without WiFi (the laptop can still send Telegram photos).
#pragma once
#define WIFI_SSID "your-2.4GHz-wifi"     // ESP32 does not do 5 GHz
#define WIFI_PASS "your-wifi-password"
#define TG_TOKEN  "123456:ABC-your-bot-token"
#define TG_CHAT   "123456789"
