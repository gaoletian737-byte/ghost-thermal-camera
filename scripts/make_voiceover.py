"""Make an English voice-over for the demo video and merge it in (new file, nothing else changed).

The silent video stays as it is: data/demo_video/ghost_thermal_camera_demo.webm.
Output (all under data/demo_video/, git-ignored):
  ghost_thermal_camera_demo_v3_voice.webm   same video stream (copied, not re-encoded) + Opus voice
  voiceover_v3.wav                           the voice track alone, 24 kHz mono
  voiceover_v3.json                          when each line starts and ends, and its speed

Voice: Kokoro-82M v1.0 (Apache-2.0), voice af_heart, through kokoro-onnx (MIT) in a separate env:
  uv venv data/tts/.venv --python 3.12
  uv pip install --python data/tts/.venv/Scripts/python.exe kokoro-onnx soundfile
  model files in data/tts/models/ from
  https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
Caption start times were measured from the silent video: the first frame of each caption.
Some words are respelled so they sound right: Keero (Kiro), seance (séance), C O two (CO2).

Run:  data\\tts\\.venv\\Scripts\\python.exe scripts\\make_voiceover.py
"""
# %% settings
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parent.parent
VID = ROOT / "data" / "demo_video"
ap = argparse.ArgumentParser()
ap.add_argument("--video", default=str(VID / "ghost_thermal_camera_demo.webm"))
ap.add_argument("--out", default=str(VID / "ghost_thermal_camera_demo_v3_voice.webm"))
ap.add_argument("--voice", default="af_heart")
ap.add_argument("--ffmpeg", default=None, help="ffmpeg.exe; default: imageio-ffmpeg in the project .venv")
ap.add_argument("--target-lufs", type=float, default=-16.0)
args = ap.parse_args()
ffmpeg = args.ffmpeg or str(sorted((ROOT / ".venv" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries")
                                   .glob("ffmpeg-*.exe"))[-1])
MODELS = ROOT / "data" / "tts" / "models"
LEAD, GAP, MAX_SPEED = 0.25, 0.20, 1.10   # s after the caption appears; s between lines; fastest speed

# %% lines: (caption start in the video [s], spoken text)
CUES = [
    (0.0, "Ghost Thermal Camera: one snapshot, twelve colours of heat."),
    (3.5, "A thermal camera sees how bright, never what colour the heat is."),
    (7.5, "A Frankenstein of optics, compressive imaging, a neural net, and physics."),
    (12.5, "A random metasurface in front of one infrared detector mixes twelve bands into one shot."),
    (18.7, "Pick a haunted night. This one was never used to train anything."),
    (24.8, "Left, an ordinary thermal camera. Two equal hot spots. Which one is the fire?"),
    (30.4, "Middle: what the ghost camera records. One coded ghost image."),
    (34.9, "Hold the seance. Least squares and SRNet decode all twelve bands from that single snapshot."),
    (42.0, "A flame at twelve hundred kelvin, embers at nine hundred, and a hot chimney that's not a fire."),
    (48.0, "And the ghost fire: swamp gas, methane, that the thermal camera could not see at all."),
    (54.6, "Flame index: a real flame's hot C O two sticks out at 4.18 microns."),
    (60.6, "Colour temperature, from two bands. No emissivity needed."),
    (65.6, "Ghost fire score: only the two methane bands brighten. Broadband changes by a tenth of a percent."),
    (72.8, "All twelve decoded bands, each stretched to full contrast."),
    (77.4, "And the truth of the simulation, for comparison."),
    (83.1, "Click the fire: the decoded spectrum in orange, the truth in white."),
    (90.8, "Now the embers: same brightness, but no C O two bump, and a cooler slope."),
    (99.0, "Scored against the simulation's truth, every check passes, on scenes never seen in training."),
    (106.2, "Summon a brand-new random night, take one snapshot, and hold the seance again."),
    (118.2, "And the ghost camera reads it again, from one snapshot."),
    (125.4, "Honest notes: simulated scenes, assumed values, and noise-free snapshots."),
    (131.4, "Built with Keero: specs, steering, hooks, property tests, and Keero Crew. "
            "All code and tests are on GitHub. Thanks for watching."),
]

# %% video length
info = subprocess.run([ffmpeg, "-hide_banner", "-i", args.video], capture_output=True, text=True).stderr
h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info).groups()
T = int(h) * 3600 + int(m) * 60 + float(s)
print(f"video {T:.2f} s, {len(CUES)} lines, voice {args.voice}")

# %% synthesise each line, fit it into its caption's time
tts = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))


def say(text, speed):
    a, sr = tts.create(text, voice=args.voice, speed=speed, lang="en-us")
    a = np.asarray(a, np.float32)
    on = np.flatnonzero(np.abs(a) > 1e-3)                  # trim silence, keep 20 ms
    pad = int(0.02 * sr)
    return a[max(on[0] - pad, 0):on[-1] + pad], sr


SR = 24000
track = np.zeros(int(np.ceil(T * SR)), np.float32)
log, prev_end = [], 0.0
for i, (t0, text) in enumerate(CUES):
    t_next = CUES[i + 1][0] if i + 1 < len(CUES) else T
    room = t_next - t0 - LEAD - GAP
    speed = 1.0
    a, sr = say(text, speed)
    assert sr == SR
    if len(a) / SR > room:                                  # too long: speak a little faster
        speed = min(MAX_SPEED, round(len(a) / SR / room + 0.02, 2))
        a, _ = say(text, speed)
    start = max(t0 + LEAD, prev_end + GAP)
    end = start + len(a) / SR
    k = int(round(start * SR))
    track[k:k + len(a)] += a[:len(track) - k]
    prev_end = end
    late = start - (t0 + LEAD)
    over = end - (t_next - GAP)
    log.append({"caption_start": t0, "voice_start": round(start, 2), "voice_end": round(end, 2),
                "speed": speed, "late_s": round(late, 2), "runs_into_next_caption_s": round(max(over, 0), 2),
                "text": text})
    flag = "  <-- late" if late > 0.05 else ""
    flag += "  <-- runs into next caption" if over > 0 else ""
    print(f"{t0:6.1f}  {start:6.2f}-{end:6.2f}  x{speed:.2f}  {text[:60]}{flag}")

track *= 10 ** (-1 / 20) / np.abs(track).max()              # peak -1 dBFS
wav = Path(args.out).with_name("voiceover_v3.wav")
sf.write(wav, track, SR, subtype="PCM_16")
json.dump({"video": Path(args.video).name, "voice": args.voice, "model": "Kokoro-82M v1.0 (kokoro-onnx)",
           "lines": log}, open(wav.with_suffix(".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# %% loudness, then merge: video copied as is, voice to Opus


def loudness(path):
    e = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:a:0", "-af",
                        "loudnorm=print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    return json.loads(e[e.rindex("{"):e.rindex("}") + 1])


gain = args.target_lufs - float(loudness(wav)["input_i"])
af = f"volume={gain:.2f}dB,alimiter=limit=0.891:level=0,aresample=48000"
subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", args.video, "-i", str(wav),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", af, "-ac", "2",
                "-c:a", "libopus", "-b:a", "128k", "-metadata:s:a:0", "language=eng", args.out], check=True)
print(f"gain {gain:+.1f} dB -> {args.out}")
print("output loudness:", {k: loudness(args.out)[k] for k in ("input_i", "input_tp")})
