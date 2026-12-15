# Vocal Repairer v0.1.0

Replace a short phrase without re-rendering the rest of a vocal. Load a 16-bit PCM WAV and an aligned alternate take, select the phrase, then compare the current edit with the proposed replacement in context. Only **Adopt** changes what you hear in the full export. Undo and redo let you revisit edits.

## Getting started

Follow the [English guide](README.md) or [日本語ガイド](README.ja.md). The local editor requires Python 3.11+ and a browser. The manual workflow needs no GPU or model. Start with a copy of your vocal and back up the entire project directory before replacing a track.

- Zoom into a selection, or start at the playhead and edit sample boundaries by keyboard.
- Align a guide, audition candidates, match volume and export a full-length mono vocal.
- Switch between Japanese and English without reloading the project.

## Compatibility evidence

[Model-free CI run 49529082620](https://github.com/twilightboy0527/vocal-repairer-oss/actions/runs/49529082620) tested commit `e9a48db2743da10fc50f70694b5f27121397892e` with Python 3.12 and Node.js 22. The results below precede the documentation and license changes.

| Runner | Passed | Skipped | Failures | Errors |
| --- | ---: | ---: | ---: | ---: |
| Windows Server 2025 | 819 | 7 | 0 | 0 |
| Ubuntu 24.04 | 789 | 37 | 0 | 0 |

All 30 required Windows-specific checks passed on Windows. Linux skipped those checks. Seven checks require optional external tools or a local audio fixture.

## Limits

macOS, external model inference and listening quality on real singing have not been validated. Synthetic PCM comparisons verify sample preservation, not perceptual quality. Very short fades can click and out-of-phase takes can cancel. Listen at both boundaries before adopting. Browser playback and device compatibility vary.

See the [MIT License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). No recordings, model weights or external runtimes are distributed.
