"""Render the timed narration cues in one Kokoro session."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from kokoro_onnx import Kokoro
import numpy as np
from soundfile import write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("voices", type=Path)
    args = parser.parse_args()
    video = Path(__file__).resolve().parent
    output = video / "work" / "narration"
    output.mkdir(parents=True, exist_ok=True)
    cues = json.loads((video / "narration.json").read_text(encoding="utf-8"))
    tts = Kokoro(str(args.model), str(args.voices))
    rate = 48000
    track = np.zeros(300 * rate, dtype=np.float32)
    for index, (start, line, end) in enumerate(cues, start=1):
        spoken = re.sub(r"\bP(\d{3})\b", lambda match: "P " + " ".join(match[1]), line)
        samples, sample_rate = tts.create(spoken, voice="am_michael", speed=1.01, lang="en-us")
        room = end - start - 0.15
        speed = max(1.0, len(samples) / sample_rate / (room - 0.06))
        # Use chained stretch filters if a fast cut needs more than one stage.
        filters = ["highpass=f=75"]
        stretch = speed
        while stretch > 2:
            filters.append("atempo=2")
            stretch /= 2
        filters.extend([f"atempo={stretch:.6f}", "loudnorm=I=-16:TP=-1.5:LRA=5"])
        pcm = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sample_rate), "-ac", "1",
             "-i", "pipe:0", "-af", ",".join(filters), "-f", "f32le", "-ar", str(rate), "pipe:1"],
            input=samples.astype("<f4").tobytes(), capture_output=True, check=True,
        ).stdout
        cue = np.frombuffer(pcm, dtype="<f4")
        offset = round((start + 0.07) * rate)
        if len(cue) > round((end - start - 0.07) * rate):
            raise ValueError(f"Cue {index} does not fit without cutting words")
        track[offset:offset + len(cue)] = cue
        print(f"Cue {index}: {len(cue) / rate:.2f}s, tempo {speed:.2f}", flush=True)
    write(output / "full-narration.wav", track, rate)


if __name__ == "__main__":
    main()
