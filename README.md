# ESP32 Tiny-LLM

Run Andrej Karpathy's 260K-parameter `stories260K` language model locally on an ESP32 microcontroller with no Wi-Fi, cloud API, or external SD card required. Built with PlatformIO using the **pioarduino** Espressif32 platform.

## Supported Boards

| Board | Environment in `platformio.ini` | Flash / PSRAM | Notes |
| :--- | :--- | :--- | :--- |
| **ESP32-S3 SuperMini** | `esp32-s3-supermini` (`lolin_s3_mini`) | 4 MB Flash / 2 MB QSPI PSRAM | Caches weights in 16-byte aligned PSRAM, enables ESP-DSP SIMD (`dsps_dotprod_f32_aes3`), native USB CDC serial |
| **ESP32-WROOM-32 DevKit V1** | `esp32doit-devkit-v1` | 4 MB Flash / No PSRAM | Reads weights directly from flash, keeps FP16 KV cache in internal DRAM |

### Hardware Reference

| ESP32-S3 SuperMini | ESP32-WROOM-32 DevKit V1 |
| :---: | :---: |
| ![ESP32-S3 SuperMini](doc/screenshots/esp32-s3-supermini.jpg) | ![ESP32-WROOM-32 DevKit V1](doc/screenshots/esp32-wroom-32-devkit.webp) |

## Features

- **Embedded model & tokenizer**: `data/stories260K.bin` (~1.05 MB) and `data/tok512.bin` (~6 KB) are embedded directly into the firmware image via `board_build.embed_files`.
- **FP16 KV cache**: Key and value caches are stored in 16-bit half precision (`MAX_SEQ_LEN = 256`) so the transformer fits within internal DRAM on PSRAM-less WROOM boards.
- **Dual-core matrix multiplication**: Splits matmul rows across Core 0 (FreeRTOS worker task) and Core 1 (main loop).
- **ESP32-S3 SIMD acceleration**: Copies model weights into 16-byte aligned PSRAM at boot and uses `dsps_dotprod_f32_aes3` from ESP-DSP.
- **Interactive serial prompt**: Generates a sample story on boot and accepts custom prompts over the serial monitor (`115200` baud).

## Project Structure

```text
esp32-ai/
├── data/
│   ├── stories260K.bin      # 260K-parameter TinyStories weights
│   └── tok512.bin           # 512-token BPE vocabulary
├── doc/
│   └── screenshots/         # Board photos
├── src/
│   └── main.cpp             # Inference engine, tokenizer, sampler, and serial loop
├── platformio.ini           # pioarduino build environments
└── README.md
```

## Getting Started

### Prerequisites

- [PlatformIO Core CLI](https://platformio.org/install/cli) or VS Code with the **pioarduino IDE** extension (`pioarduino.pioarduino-ide`)
- An **ESP32-S3 SuperMini** or **ESP32-WROOM-32 DevKit V1** board and USB cable

### 1. Clone the Repository

```bash
git clone https://github.com/ssit-helix1302/esp32-ai.git
cd esp32-ai
```

### 2. Select Your Target Board

`platformio.ini` keeps one environment active at a time to avoid a PlatformIO IDE multi-environment task-loading issue.

- **For ESP32-S3 SuperMini (default):** No changes needed. `[env:esp32-s3-supermini]` is already active using `board = lolin_s3_mini` and `huge_app.csv` partitioning.
- **For ESP32-WROOM-32 DevKit V1:** Open `platformio.ini`, comment out `[env:esp32-s3-supermini]`, and uncomment `[env:esp32doit-devkit-v1]` (uses `no_ota.csv` partitioning to fit the ~1 MB embedded weights).

### 3. Build, Flash, and Monitor

Using the PlatformIO CLI:

```bash
# Build firmware
pio run

# Upload to board
pio run -t upload

# Open serial monitor
pio device monitor -b 115200
```

If you are using VS Code with pioarduino IDE, use the **Build**, **Upload**, and **Monitor** actions in the PlatformIO/pioarduino sidebar.

> **Tip for ESP32-S3 SuperMini:** If the board does not show up or fails to enter flashing mode over native USB, hold **BOOT**, press and release **RST**, then release **BOOT** before uploading. Press **RST** again after flashing if serial output does not appear immediately.

### 4. Run Prompts

Once booted, the serial monitor prints chip diagnostics (chip model, clock speed, PSRAM, and free DRAM), runs a startup prompt (`"Who are you ?"`), and then waits for input:

```text
Type a story prompt and press Enter:
```

Enter any short phrase (for example, `Once upon a time`) and press **Enter** to generate up to 256 tokens along with token throughput (`tok/s`) and remaining free heap memory.

## Credits

- **[Circuit Digest](https://circuitdigest.com/)** for the original project idea and tutorial on running Tiny-LLM on ESP32 boards ([Circuit-Digest/ESP32-Tiny-LLM](https://github.com/Circuit-Digest/ESP32-Tiny-LLM)).
- **[Andrej Karpathy](https://github.com/karpathy)** for [`llama2.c`](https://github.com/karpathy/llama2.c) and the `stories260K` / `tok512` TinyStories model files.
- **[pioarduino](https://github.com/pioarduino/platform-espressif32)** for maintaining the Arduino-ESP32 PlatformIO toolchain used to build this project.
