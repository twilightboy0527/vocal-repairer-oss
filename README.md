# Vocal Repairer

[日本語で読む](README.ja.md)

Fix a syllable in a dry vocal track. Mark the word, listen to a replacement in context, and export the full vocal with the rest of the performance intact.

**Only edits you choose with Adopt reach the export.** You can compare several takes, keep the original, or undo an edit. Manual editing runs in your browser and connects to Python 3.11 or newer on your computer. It needs no model, GPU, or online account.

![Vocal Repairer showing two waveforms, a selected syllable and listening controls with synthetic audio](docs/rc2-en.png)

Choose English or 日本語 in the toolbar. The editor remembers your choice in this browser. Open **Quick start** for a walkthrough. Project names, filenames and your own labels stay as entered.

## Start the editor

Open a terminal in the folder containing `pyproject.toml`. Use one of the following commands with [Python 3.11+](https://www.python.org/downloads/) installed.

**Windows PowerShell**

```powershell
$env:PYTHONPATH = "src"
python -m vocal_repairer --data-dir .local-data --open
```

**Linux or macOS**

```sh
PYTHONPATH=src python3 -m vocal_repairer --data-dir .local-data --open
```

If the browser stays closed, visit [127.0.0.1:8765](http://127.0.0.1:8765/). Keep the terminal open while editing. Press **Ctrl+C** there to stop the server. Closing the tab leaves it running. If the port is busy, append `--port 8766` and use the address printed in the terminal.

<details>
<summary>Windows setup with uv</summary>

With [uv](https://docs.astral.sh/uv/) installed, run `.\scripts\setup.ps1` once, then `.\scripts\run.ps1` each time you start the editor. Setup may download build tools. The launcher runs uv offline with the frozen lockfile. If uv is absent from PATH, it looks for a previously prepared `.venv`. Neither script installs models.

</details>

## Your first repair

Start with two **16-bit PCM WAV** files you have permission to edit. Use an isolated vocal without backing or reverb and an aligned copy with one word already fixed in your audio editor. Keep the same start time and length when you export the copy. This lets you try the whole workflow without cutting a clip by hand.

1. Choose **New**, name the project, select **44,100 or 48,000 Hz** to match the vocal, and click **Create**.
2. Drop the vocal you want to fix onto **Current Cover**. This track sets the project length. For this manual edit you can leave the other tracks empty.
3. Drag across the word on the purple Current Cover waveform. Scroll down past **Compare** to **Repair Inspector**. In section 3, leave **Manual Candidate** selected and choose **Create repair region**. A *repair* marks where you want to edit.
4. In section 4, click **Import candidate WAV** and choose the corrected copy. A *candidate* is one possible replacement. The editor extracts just the part it needs.
5. Listen to **Context A** for the current edit and **Context B** for a temporary version with this replacement. Listen for a change in the singer’s tone, a missing breath or a click at either edge. **Play clip** plays the candidate alone.
6. Choose **Adopt** to keep it. If the original sounds better, leave the candidate unused or choose **Reject**. Rejected clips remain available for listening.
7. Click **Export repaired vocal** at the top to save a full-length **mono PCM16 WAV**. Import it at the original start time in your recording software to hear it with the backing track.

### How much audio changes?

| Waveform range | What it means |
| --- | --- |
| Purple · Semantic | The word or syllable you selected. |
| Green · Blend | The edit and its transitions. Samples outside all adopted blend ranges match the project's working vocal exactly. |
| Orange · Render | Extra context used for the clip and preview. A short replacement WAV must cover this entire range. |

The inspector shows sample ranges as `[start, end)`. For example, a Render range of `[48000, 72000)` needs **24,000 samples**, exactly half a second at 48 kHz. Import accepts that length or the full project length, measured after conversion to the project rate. The editor never stretches a take to fit.

The editor keeps the imported file and makes a working copy. It averages stereo channels to mono and uses linear resampling if the rate differs. Supply mono PCM16 at the project rate to avoid either conversion. Convert 24-bit WAV, float WAV or FLAC to PCM16 WAV before using the browser. Export contains vocals only, without backing, EQ, reverb or automatic normalization.

### Compare levels before adopting

Choose **Adjust volume** on an available candidate. Try the slider, the ±0.5 dB buttons or **Match volume** for a suggested level based on RMS. Play **Preview adjusted B** and listen through both transitions. After a successful preview, **Save at this volume** saves a separate version. Adopt the version you want. Expand **Other volume versions** to compare earlier versions.

Manual gain is limited to ±24 dB. Lower the gain if the preview would clip. Context B and volume changes are available before adoption. Undo the adoption to compare again. Where nearby fades overlap, listen to both edits together in Context B. Incompatible overlaps block adoption.

Short fades can click even when an edit matches the requested duration. Listen at both edges. If the voice thins out during a crossfade, check timing and polarity before increasing gain. Keep the original when a replacement sounds worse.

### Navigate and revise

- To start without dragging, focus **Select 1 second from playhead**, press Space, and enter the Start and End samples. The end sample is excluded. The range stops at the end of the track. Clear any earlier selection first.
- In text fields, undo edits the text. With focus on a button, Space activates that button.

- Click a waveform to seek. Press **Space** to play or stop. Click outside a preview's Render range to return to the full track.
- Zoom with the slider or **Ctrl + mouse wheel**. Use **Fit selection** to focus on your selection and **Fit all** to fit the song.
- **Esc** clears an unsaved selection outside text fields. **Ctrl+Z** clears that selection first, then steps through project history. **Ctrl+Shift+Z** redoes an edit.
- **Cancel** removes a draft repair before it has candidates. Undo restores the draft.
- **Export repair region as WAV** exports the combined blend range of the selected repair group when it contains an adopted candidate.

![Selected syllable at 9× zoom with synthetic waveforms](docs/selection.png)

## Work with a guide

If you have the original performance behind a converted vocal, place it on **Original Vocal (Guide)** (Original Vocal). Check the same consonant on both tracks. Use **Align** to line them up and **Confirm alignment** to confirm **before creating any repairs**. The offset is fixed while repairs exist.

Select on Current Cover and choose **Add repair with aligned guide** to bind the matching guide passage. The tracks can have different lengths if the guide includes the entire mapped Render range. The mapping is an integer shift, `guide sample = project sample + offset`. Check timing by ear, especially if the performances drift.

<details>
<summary>Optional experimental generation with Local Vevo2</summary>

Generation is off by default. This experiment requires a separately prepared, trusted Windows environment with CUDA, Amphion, Vevo2 checkpoints and cached Whisper weights. See the [adapter's required files](src/vocal_repairer/adapters/vevo2_fm.py). The editor does not download models. Production model execution stays disabled. Offline flags do not enforce network isolation at the operating system level.

Start with the PowerShell command below, replacing the path with your approved runtime directory.

```powershell
$env:PYTHONPATH = "src"
python -m vocal_repairer --data-dir .local-data --open --vevo2-runtime-root 'C:\path\to\approved-vevo2-runtime'
```

Check **Adjust the render range for Local Vevo2** before adding a session repair. This can extend Render to a compatible frame boundary while leaving Semantic and Blend unchanged. The render must fit the tracks and stay within 30 seconds. Existing repairs are unchanged. Current Cover provides the voice reference. The optional Reference Voice track is unused.

Choose **Generate Candidate** on the repair and confirm one attempt. Opening the editor and marking a repair do not trigger inference. There is no automatic retry or adoption. If the connection drops, reload the candidate list before deciding whether to use **Retry / Generate Another**. Judge pronunciation and voice identity by listening.

</details>

## Storage and recovery

The server accepts loopback connections only. Keep the data directory private. The default `.local-data/` contains imported audio, candidates, project history and job records. Git does not back it up. Audio can accumulate because unused files are retained.

Use a local drive that supports hard links, such as NTFS or ext4, for the active data directory. Audio imports can fail on exFAT. If a save is interrupted, reopen the project to check the last saved revision. The history index and snapshots are required for recovery. Copying only `project.json` is insufficient.

Stop the server and any jobs, then copy the **entire data directory** to a new folder, preferably on another drive. Restore to a separate copy and point `--data-dir` at it to verify the result. Back up outside recordings, models and runtimes separately.

Back up **before replacing a track**. Replacing either main track resets guide alignment. A different Current Cover marks previous repairs `stale_base` and removes their adoptions from the active version. Create new repairs on the new vocal.

## Developer notes

- Run `PYTHONPATH=src python3 -m vocal_repairer canonicalize-pair --help` for the separate command to prepare equal-length GUIDE and TARGET WAV files plus a manifest. Supply independent source sample ranges and a project rate. PCM24 WAV and FLAC require explicitly configured, verified media tools.
- Overlay Preview creates a separate preview. Promotion requires recorded provenance via the server API. Keep both the WAV and its metadata protected.
- The [test workflow](.github/workflows/model-free.yml) targets Ubuntu and Windows with Python 3.12 and Node.js 22. Node.js runs the JavaScript tests and syntax check. From a POSIX shell run the commands below. On Windows with uv setup complete, use `.\scripts\test.ps1` and the same Node.js syntax check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -t . -v
node --check src/vocal_repairer/static/app.js
```

## License

The original code and documentation that the copyright holder has authorized for distribution are licensed under the [MIT License](LICENSE). Copyright (c) 2026 twilightboy0527. See [third-party notices](THIRD_PARTY_NOTICES.md) for exclusions.

[Version 0.1.0](RELEASE.md) passed model-free CI on Windows Server 2025 and Ubuntu 24.04. macOS, real singing quality and external model execution remain unverified.
