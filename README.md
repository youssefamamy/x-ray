# X-ray Cam

A webcam effect that shows your bones. Pinch your thumb and index finger, drag a window
open in the air, and see your skull and hands behind it. The skull turns with your head
and its jaw opens with your mouth.

Video is processed on your computer and never uploaded. It is only saved if you press `R`.

## Run

1. Install [uv](https://docs.astral.sh/uv/).
2. On this page, click **Code > Download ZIP** and unzip it.
3. Open a terminal in that folder and run:

```bash
uv run xray_cam.py
```

The first run downloads what it needs, so it takes longer.

On a Mac you can double-click `X-ray Cam.command` instead.
If your Mac says it cannot be opened, run `chmod +x "X-ray Cam.command"` in the project folder once.

- **Open a window:** pinch, drag, let go. The mouse works too.
- **Move a window:** pinch or drag inside it.
- **Remove a window:** right-click it.

| Key | Action |
|---|---|
| `1` `2` `3` `4` | X-ray, Thermal, Outline, Pixel |
| `T` | Change color |
| `H` | Show or hide tracking marks |
| `X` | Remove the last window |
| `C` | Clear all windows |
| `R` | Start or stop recording (video only, saved in this folder) |
| `M` | Mute or unmute |
| `Q` | Quit |

Options: `--camera 1`, `--width 960 --height 540`, `--mute`, `--no-mirror`.

## Use it in Zoom, Teams or Meet

Install [OBS](https://obsproject.com/), start and stop its virtual camera once, then run:

```bash
uv run xray_cam.py --virtual
```

Choose **OBS Virtual Camera** in the meeting app.

## How it works

- MediaPipe finds your face and hands.
- The skull is described as distance fields in code and turned into a mesh at startup, so there are no 3D model files.
- OpenGL (ModernGL) draws the bones with a shader that glows at the edges.
- NumPy synthesises the sounds.

The bones are an illustration, not a medical image, and Thermal is a brightness effect, not a heat reading.
Needs OpenGL 3.3. Developed on an Apple silicon Mac; not tested on Windows or Linux.

## Credits

Idea inspired by a reel by [elivtley](https://www.instagram.com/reel/DhKenOKpuJI/).
This is an independent implementation that uses none of their code or assets.
