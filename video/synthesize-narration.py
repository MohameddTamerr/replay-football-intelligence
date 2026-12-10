"""Render the timed narration cues in one Kokoro session."""

import argparse
import json
from pathlib import Path

from kokoro_onnx import Kokoro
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
    for index, (_, line) in enumerate(cues, start=1):
        samples, sample_rate = tts.create(line, voice="am_michael", speed=0.96, lang="en-us")
        write(output / f"cue-{index}.wav", samples, sample_rate)
        print(f"Cue {index}: {len(samples) / sample_rate:.2f}s", flush=True)


if __name__ == "__main__":
    main()
