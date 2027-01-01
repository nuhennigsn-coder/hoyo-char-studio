"""Realtime AI Lip-Sync & Blink Driver for Genshin / PMX / VRM 1.0 Avatars.

Converts any Spanish/English/Japanese text into a timed sequence of PMX/Genshin
vowel Shape Key keyframes (`あ`, `い`, `う`, `え`, `お`) + natural eye blinks (`まばたき`)
and optional emotion overlay (`笑い`, `びっくり`, etc.) for realtime AI avatars.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

VOWEL_TO_PMX = {
    "a": "あ",
    "á": "あ",
    "i": "い",
    "í": "い",
    "y": "い",
    "u": "う",
    "ú": "う",
    "w": "う",
    "e": "え",
    "é": "え",
    "o": "お",
    "ó": "お",
    "あ": "あ",
    "い": "い",
    "う": "う",
    "え": "え",
    "お": "お",
}

EMOTION_TO_PMX = {
    "neutral": {},
    "happy": {"笑い": 0.65},
    "wink": {"ウィンク": 0.90},
    "surprised": {"びっくり": 0.75},
}


def generate_lipsync(
    text: str,
    fps: int = 30,
    chars_per_sec: float = 14.0,
    emotion: str = "neutral",
) -> dict[str, Any]:
    """Generates a smooth timed Shape Key track (PMX/Genshin names) from text."""
    fps = max(12, min(120, fps))
    cps = max(4.0, chars_per_sec)
    total_sec = max(0.4, len(text) / cps)
    total_frames = int(round(total_sec * fps)) + 1
    base_emotion = EMOTION_TO_PMX.get(emotion.lower(), {})

    keyframes: list[dict[str, Any]] = []
    for frame in range(total_frames):
        t = frame / float(fps)
        char_pos = t * cps
        idx = int(char_pos)
        weights: dict[str, float] = dict(base_emotion)

        if 0 <= idx < len(text):
            ch = text[idx].lower()
            viseme = VOWEL_TO_PMX.get(ch)
            if viseme is not None:
                # Smooth bell envelope over the character's active window
                frac = char_pos - idx
                amp = 0.85 * (1.0 - abs(frac - 0.5) * 1.6)
                if amp > 0.05:
                    weights[viseme] = round(max(0.0, min(1.0, amp)), 3)

        # Natural blink every ~3.4 seconds (duration ~0.16s)
        blink_phase = t % 3.4
        if 3.22 <= blink_phase <= 3.38:
            mid = 3.30
            b = 1.0 - abs(blink_phase - mid) / 0.08
            weights["まばたき"] = round(max(0.0, min(1.0, b)), 3)

        keyframes.append({"frame": frame, "time_s": round(t, 4), "weights": weights})

    return {
        "text": text,
        "emotion": emotion,
        "fps": fps,
        "duration_s": round(total_sec, 3),
        "frame_count": len(keyframes),
        "keyframes": keyframes,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Generate PMX/Genshin Lip-Sync + Blink Shape Key track from text")
    p.add_argument("text", help="Spoken dialogue text")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--emotion", default="neutral", choices=list(EMOTION_TO_PMX.keys()))
    args = p.parse_args()
    print(json.dumps(generate_lipsync(args.text, fps=args.fps, emotion=args.emotion), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
