# Installation guide – from a new Raspberry Pi to the first inspected part

This guide assumes **no previous knowledge**: you have a new Raspberry Pi, a camera and a laptop, and you have
never used this project (or maybe a Raspberry Pi) before. Follow the steps in order. Every command is meant to be
copied and pasted; text in `<angle brackets>` is a placeholder you replace (for example `<user>` → `student`).

Time needed: about 1 hour, most of it waiting for downloads.

| Step | What you do | Where |
|---|---|---|
| [0](#0-what-you-need) | Collect the hardware | – |
| [1](#1-optional-try-it-on-your-laptop-first) | *(optional)* Try the software on your laptop with the simulator | laptop |
| [2](#2-write-the-operating-system-onto-the-sd-card) | Write Raspberry Pi OS onto the SD card | laptop |
| [3](#3-connect-the-hardware-and-start-the-pi) | Connect camera, power and network, start the Pi | Pi |
| [4](#4-log-in-to-the-pi-from-your-laptop-ssh) | Log in to the Pi from the laptop (SSH) | laptop → Pi |
| [5](#5-update-the-pi-and-check-the-camera) | Update the Pi, check the camera | Pi |
| [6](#6-download-the-project) | Download the project | Pi |
| [7](#7-install-the-project) | Install the project | Pi |
| [8](#8-start-the-program-and-open-the-web-page) | Start the program, open the web page | Pi + laptop |
| [9](#9-first-set-up-at-the-conveyor) | Mount the camera, calibrate, teach in the first part, inspect | browser |
| [10](#10-autostart-start-with-the-pi) | Start automatically when the Pi boots | Pi |
| [11](#11-optional-lcd-display) | *(optional)* LCD piece counter | Pi |
| [12](#12-updating-to-a-new-version) | Update to a new version | Pi |
| [13](#13-troubleshooting) | Troubleshooting | – |

Words used in this guide:

| Word | Meaning |
|---|---|
| **Terminal** | A window in which you type commands. On the laptop: *PowerShell* (Windows) or *Terminal* (macOS/Linux). |
| **SSH** | Logging in to the Pi's terminal over the network from your laptop – no screen or keyboard on the Pi needed. |
| **sudo** | Runs a command with administrator rights. It asks for the password of your Pi user. |
| **Repository / Git** | The project's source code on GitHub, and the tool that downloads and updates it. |
| **`.venv`** | The project's own Python environment (a folder with the Python packages it needs). |
| **`config.json`** | The settings file of the program, in the project folder. |
| **Part type / model** | A kind of part the system has learned (e.g. "Plate A"). Each one is taught in once with good parts. |

---

## 0. What you need

| Item | Recommendation | Notes |
|---|---|---|
| Raspberry Pi | **Raspberry Pi 5** (4 GB or more) | A Pi 4 or Pi 3 Model B also works, but slower. |
| Power supply | Official supply for your Pi (Pi 5: 27 W USB-C) | Weak supplies cause random crashes. |
| microSD card | 32 GB, class A2 | Holds the operating system and the results. |
| Camera | **USB camera**, e.g. Logitech C310 – *or* Raspberry Pi **Camera Module** v2/v3/HQ | Pi 5 + Camera Module: you need the Pi 5 camera cable (narrow 22-pin end). |
| Lighting | A constant lamp (LED), no daylight on the parts | Stable light matters more than anything else for image processing. |
| Laptop | Windows, macOS or Linux | For writing the SD card and for the web page. |
| SD card reader | Built into the laptop or USB | |
| Network | Wi-Fi or a LAN cable; Pi and laptop in the **same** network | University networks (e.g. eduroam) often block devices from seeing each other – a phone hotspot or a small router works. |
| *Optional* | Grove-LCD RGB Backlight (16 × 2, I²C) | Piece counter next to the conveyor (section 11). |

---

## 1. *(Optional)* Try it on your laptop first

You can run the whole program on a laptop **without any camera**: a built-in simulator generates a conveyor belt
with metal plates, some of them defective. This is the quickest way to understand what the system does.

You need **Python 3.11 or newer** ([python.org](https://www.python.org/downloads/); on Windows tick *Add python.exe
to PATH* during installation) and **Git** ([git-scm.com](https://git-scm.com/downloads)).

```bash
git clone https://github.com/kirukh/EdgeAI.git
cd EdgeAI
python3 -m venv .venv
```

Activate the environment – **macOS/Linux:**
```bash
source .venv/bin/activate
```
**Windows (PowerShell):**
```bash
.venv\Scripts\Activate.ps1
```

Then install and start:
```bash
pip install -e ".[dev]"
qc web --camera sim
```
Open <http://localhost:8000> in the browser, press **＋ Teach in new part**, enter a name and wait until 15 parts
have passed – then press **▶ Start inspection**. Stop the program with `Ctrl+C` in the terminal.

---

## 2. Write the operating system onto the SD card

1. Install the **Raspberry Pi Imager** on the laptop: <https://www.raspberrypi.com/software/>.
2. Put the microSD card into the laptop and start the Imager.
3. Choose:
   - **Device:** your Raspberry Pi model,
   - **Operating system:** *Raspberry Pi OS (64-bit)* – the normal version with desktop is fine; *Raspberry Pi
     OS Lite (64-bit)* (no desktop) also works and is a bit faster,
   - **Storage:** your SD card (check the size – everything on it will be erased).
4. When the Imager offers to **customise the settings** (OS customisation – called *Edit settings* in older
   versions), say yes and set:
   - **Hostname:** `qc-pi` (the name of the Pi in the network – this guide uses it),
   - **Username and password:** e.g. `student` and a password you will remember. There is **no default
     user `pi`** any more – you must set one here,
   - **Wi-Fi:** network name (SSID), password and your country (skip this if you use a LAN cable),
   - **Time zone and keyboard layout,**
   - **Services / Remote access: enable SSH** with password authentication.
5. Write the card and wait until the Imager says it is finished. Then remove the card.

---

## 3. Connect the hardware and start the Pi

1. Put the SD card into the Pi.
2. **Camera:**
   - *USB camera:* plug it into any USB port (the blue USB 3 ports are best).
   - *Camera Module:* connect it **only while the Pi is switched off**. Lift the latch of the camera
     connector, push the ribbon cable in (the contacts point towards the latch side shown in the camera's
     manual), close the latch.
3. Network cable (if you use one).
4. Connect the power supply last – the Pi starts by itself. The **first start takes 2–5 minutes** (the Pi
   enlarges the file system and restarts once).

---

## 4. Log in to the Pi from your laptop (SSH)

Open a terminal on the laptop (Windows: *PowerShell*) and type:

```bash
ssh <user>@qc-pi.local
```

- The first time you are asked `Are you sure you want to continue connecting?` → type `yes`.
- Enter the password you chose in the Imager (nothing is shown while you type – that is normal).
- You are logged in when the prompt changes to something like `student@qc-pi:~ $`. Every command from now on
  is typed **in this window** and runs on the Pi.

**`Could not resolve hostname`:** the laptop cannot find the name `qc-pi.local`. Look up the Pi's IP address in
your router (or connect a screen to the Pi and run `hostname -I`), then use `ssh <user>@<IP address>`.

*Alternative without SSH:* connect a screen, keyboard and mouse to the Pi and open the *Terminal* on its desktop.

---

## 5. Update the Pi and check the camera

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y git
sudo reboot
```
The SSH connection ends with the reboot. Wait one minute, then log in again (`ssh <user>@qc-pi.local`).

Check Python and the camera:
```bash
python3 --version                    # must show 3.11 or newer
hostname -I                          # the Pi's IP address – write it down for the browser
```
**USB camera:**
```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices              # shows e.g. "UVC Camera (046d:081b)" with /dev/video0
```
**Camera Module:**
```bash
rpicam-hello --list-cameras          # shows e.g. "imx219" (v2), "imx708" (v3) or "imx477" (HQ)
```
No camera listed: switch the Pi off (`sudo poweroff`, wait until the green LED stops blinking, unplug the power),
check the cable, start again.

---

## 6. Download the project

```bash
cd ~
git clone https://github.com/kirukh/EdgeAI.git
cd ~/EdgeAI
git log --oneline -1                 # shows the version you have
```
The project is now in the folder `~/EdgeAI` (`~` is your home folder, e.g. `/home/student`).

No network on the Pi? Download the ZIP on the laptop (GitHub → *Code* → *Download ZIP*), copy it with
`scp EdgeAI-main.zip <user>@qc-pi.local:~` and unpack it on the Pi with `unzip EdgeAI-main.zip && mv EdgeAI-main EdgeAI`.

---

## 7. Install the project

The install script does everything: it installs the system packages, creates the Python environment `.venv`,
installs the Python packages and creates `config.json`. Run it **without autostart** first, so you see the
program's messages directly:

```bash
cd ~/EdgeAI
bash deploy/install.sh --usb --no-autostart      # USB camera (e.g. Pi 5 + Logitech C310)
```
or
```bash
cd ~/EdgeAI
bash deploy/install.sh --no-autostart            # Camera Module on the camera connector
```

The script asks for your password once (for `sudo`) and then for a **setup PIN** – choose 4 digits and **write
them down**. The PIN protects the setup area of the web page. Output (shortened):

```
== 1/5 Python and camera library
   Python 3.13.5, picamera2 present
== 2/5 Python environment .venv
== 3/5 Python packages
   all packages present
   NumPy 2.2.4, OpenCV 4.10.0, SciPy 1.15.2, Flask 3.1.1
== 4/5 Configuration
   Choose a PIN for the setup area (digits, e.g. 4711; empty = random): 4711
   template: config.example.json
   config.json created – camera: usb:0, setup PIN: 4711  (write it down; change it in config.json)
   config.json is valid
== Done (no autostart). Start by hand: …
```

What the script does, and why:

| Step | What | Why |
|---|---|---|
| 1 | Checks Python ≥ 3.11; installs the system packages with `apt` (`python3-picamera2` or `v4l-utils`, OpenCV, SciPy, Flask, waitress) | The Pi camera library `picamera2` only exists as a system package, not on pip. |
| 2 | Creates `.venv` with `--system-site-packages` | A Python environment of its own that can still use the system's camera library. |
| 3 | Installs whatever is still missing into `.venv` with pip – ready-made packages only, **NumPy stays the system version** | `picamera2` is built for the system NumPy; a different version would break the camera. Never hours of compiling on the Pi. |
| 4 | Copies `config.example.json` to `config.json`, sets the camera (`pi`, `usb:0` or `sim`) and your PIN | One settings file for everything. An existing `config.json` is never overwritten. |
| 5 | Autostart – skipped with `--no-autostart` | Section 10. |

The script can be run again at any time (after an update, after an error): it only does what is still missing.

**Without sudo rights** (e.g. a shared lab Pi): the script also works – it installs everything into `.venv`. Only
the camera library must already be there (`picamera2` is pre-installed on Raspberry Pi OS; for a USB camera ask an
administrator for `v4l-utils`).

---

## 8. Start the program and open the web page

```bash
cd ~/EdgeAI
.venv/bin/qc web
```
The program prints, among other lines, `Configuration: /home/<user>/EdgeAI/config.json`, `Camera: …` and
`Web UI: http://0.0.0.0:8000/`. It keeps running in this window; **stop it with `Ctrl+C`**.

On the laptop, tablet or phone (same network) open the browser at:
```
http://qc-pi.local:8000          (or http://<IP address of the Pi>:8000)
```
You see the **operator screen** with the live camera image. The button **🔒 Setup** (top right) opens the setup
area with your PIN.

![Operator screen](screenshot_operator.png)

---

## 9. First set-up at the conveyor

### 9.1 Mount the camera and the light

- Camera **vertically above the belt**, at a fixed height, firmly mounted – it must not move later.
- **Even, constant light** (LED). Shield daylight and lamps that flicker.
- **Contrast:** bright metal parts on a matt, dark belt (or a backlight underneath) work best.
- Logitech C310: fixed focus, sharp from about 40 cm. Camera Module v2/HQ: focus by turning the lens – use the
  *focus assistant* (setup area → tab *Setup* → *Camera & focus*): lay a part under the camera and turn the lens
  slowly until the value shows about 100 %.

### 9.2 Choose the capture mode

Setup area → tab **Setup** → *Take the picture*:

| Mode | When |
|---|---|
| *while the part passes the centre* | continuous belt |
| *when the part rests in the centre* | stop-and-go belt (sharpest images) |
| *only with the capture button* | no belt: lay a part under the camera and press *Capture* (or the space bar) |

### 9.3 Calibrate the camera (recommended, once per camera set-up)

Corrects the lens distortion and uneven brightness, and gives measurements in millimetres.
Setup area → tab **Setup** → *Camera calibration*:

1. **Download the checkerboard**, print it at **100 %** ("actual size", not "fit to page"), glue it flat onto
   cardboard. Measure one square with a ruler and enter the value (normally 25 mm).
2. **Lens:** hold the board under the camera, completely visible, press *Board picture*. Repeat 15 times or more,
   each time in another place (corners, edges, middle) and slightly tilted, until the coverage shows ≥ 80 %. Then
   *Compute lens correction* – the error should be below 0.5 px.
3. **Scale:** lay the board **flat on the belt**, where the parts lie → *Measure scale*. From now on dimensions are
   shown in mm.
4. **Flat field:** lay a sheet of **white paper** that fills the whole picture → *Record flat field*.

Repeat the calibration when the camera is moved or its height changes; after a lamp change only the flat field.
Part types taught before a new calibration must be taught in again (the program warns you).

### 9.4 Teach in the first part type

On the operator screen: **＋ Teach in new part** → enter a name → *Next* → lay **one good part** in the middle →
*Adjust camera automatically* (exposure, white balance, zoom) → *Next* → feed **15–30 good parts**, each placed a
little differently (belt running, or one by one with *Capture* in the manual mode). The first part measures the
belt direction and is not counted. When enough parts are collected, the model is created by itself.

Only **good** parts! The system learns what "good" looks like and how much good parts vary – it does not need
examples of defects.

### 9.5 Inspect

Press **▶ Start inspection**. Every part gets a big **OK** or **NOK**; for NOK the defect is named and marked in
the picture. If a result is wrong, use *Result wrong?* – the model learns from these decisions (see the README,
*Continuous improvement*). At the end of a batch press **✓ Finish batch**: all results are saved as a ZIP file in
`data/archive` and the counters start again.

### 9.6 Check the speed

Stop the program (`Ctrl+C`) and run:
```bash
.venv/bin/qc benchmark
```
It shows how long each processing step takes on this Pi.

---

## 10. Autostart: start with the Pi

When everything works, let the program start automatically at every boot:
```bash
cd ~/EdgeAI
bash deploy/install.sh --usb          # without --no-autostart; --usb only for a USB camera
```
The program now runs in the background as the service `qc` and restarts itself after an error.

| Task | Command |
|---|---|
| Restart (e.g. after changing `config.json`) | `sudo systemctl restart qc` |
| Show the live log | `journalctl -u qc -f` (end with `Ctrl+C`) |
| Stop now | `sudo systemctl stop qc` |
| Switch the autostart off | `sudo systemctl disable --now qc` |

Without sudo rights the script creates a *user service* instead – use the same commands with
`systemctl --user …` / `journalctl --user -u qc -f` and without `sudo`. The program also always writes its log to
`~/EdgeAI/data/logs/qc.log`.

**Only one program can use the camera.** Before starting `qc web` or `qc benchmark` by hand, stop the service.

---

## 11. *(Optional)* LCD display

A Grove-LCD RGB Backlight next to the conveyor shows the piece counter and the result in colour.

1. Connect it to the Pi's I²C pins: SDA (pin 3), SCL (pin 5), 5 V (pin 2), GND (pin 6).
2. Switch I²C on and install the tools:
   ```bash
   sudo raspi-config nonint do_i2c 0
   sudo apt install -y python3-smbus i2c-tools
   i2cdetect -y 1                    # should show 3e (text) and 30 (backlight; 62 on older displays)
   ```
3. In `~/EdgeAI/config.json` set `"lcd": { "enabled": true, … }` (open the file with `nano config.json`, save with
   `Ctrl+O`, `Enter`, exit with `Ctrl+X`).
4. Test it (service stopped): `.venv/bin/qc lcd-test` – it runs through every state with its colour.

In operation: line 1 `Part <n>` (piece counter), line 2 `OK` (green) / `NOT OK` (red); blue = ready / stopped;
orange = unsure result.

---

## 12. Updating to a new version

```bash
sudo systemctl stop qc 2>/dev/null; systemctl --user stop qc 2>/dev/null   # if the autostart is used
cd ~/EdgeAI
git pull                                       # models, results, config.json and .venv stay
bash deploy/install.sh --usb --no-autostart    # adds what the new version needs (--usb for a USB camera)
```
Settings that are new in a version are **not** copied into an existing `config.json` – their default values apply.
To change one, copy the entry from `config.example.json` into `config.json`.

**Never delete the folder `~/EdgeAI/data`** – it holds the taught part types (`data/models`), the calibration, the
database and all results.

---

## 13. Troubleshooting

| Message / problem | Cause and fix |
|---|---|
| `ssh: Could not resolve hostname qc-pi.local` | Use the IP address instead (router, or `hostname -I` on the Pi). University Wi-Fi may block it – use a hotspot. |
| `Permission denied (publickey,password)` | Wrong user name or password – the ones set in the Imager. |
| `The camera library picamera2 is missing` | `sudo apt install python3-picamera2` (or ask an administrator), run the script again. |
| `Python cannot create environments` | `sudo apt install python3-venv` |
| `pip could not install …` | `sudo apt install python3-opencv python3-scipy python3-flask python3-waitress`, run the script again. |
| `.venv uses NumPy …, the camera library is built for NumPy …` | `.venv/bin/pip uninstall -y numpy`, run the script again. |
| `Configuration error …` at start | The message names the wrong entry in `config.json`. |
| `Camera 'usb:0' could not be opened` | Camera plugged in? `v4l2-ctl --list-devices` – another number (`/dev/video2` → `usb:2`) goes into `config.json` → `"camera": {"source": …}`. Another program using it (service running)? |
| No camera / black image (Camera Module) | Pi off, check the cable and its direction; `rpicam-hello --list-cameras` (program stopped). |
| `Address already in use` | The program is already running (autostart) → `sudo systemctl stop qc`. |
| Page does not load in the browser | Same network? Address `http://<IP>:8000`? Program running (`journalctl -u qc -f`)? |
| PIN forgotten | `grep setup_pin ~/EdgeAI/config.json` |
| "… was taught with another camera calibration" | Teach the part type in again (section 9.4). |
| *Board picture*: "Checkerboard not found" | Whole board in the picture, sharp, no reflections, printed board flat. |
| "The image is getting blurry" / drift warning | Clean the lens, check focus/distance and light, teach the part in again if the set-up changed. |
| LCD stays dark | Start message `LCD display: off` → `"lcd": {"enabled": true}`; `not reachable` → cable, I²C on, `i2cdetect -y 1`. |

Still stuck? The log (`journalctl -u qc -f` or `~/EdgeAI/data/logs/qc.log`) names the cause in almost every case.

---

## Appendix: installation by hand (what the script does at its core)

```bash
cd ~/EdgeAI
sudo apt install -y python3-venv python3-picamera2 python3-opencv python3-scipy python3-flask python3-waitress
python3 -m venv --system-site-packages .venv       # environment that sees the system packages
.venv/bin/pip install --no-deps -e .               # registers the command "qc"
cp config.example.json config.json                 # then set "setup_pin" and "camera.source"
.venv/bin/qc web
```
