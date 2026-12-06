// Copy this file to secrets.h (same folder, git-ignored) to turn on Wi-Fi mode: the board then also posts its
// telemetry once a second straight to the platform. Without secrets.h the firmware only writes to USB serial.
#pragma once
#define WIFI_SSID "your-network"
#define WIFI_PASSWORD "your-password"
#define SERVER_URL "http://192.168.1.10:8090"           // the laptop LAN address printed by server.py --host 0.0.0.0
#define DEVICE_KEY "same-value-as-the-server-DEVICE_KEY"
