# Third-party notices

These notes cover the Vocal Repairer source distribution. The editor declares no external Python runtime dependencies in [pyproject.toml](pyproject.toml). It uses Python’s standard library, local HTML, CSS and JavaScript, and browser audio APIs. No third-party browser library, webfont, model weights, inference environment, media executable or vocal recording is bundled.

## Tools installed or run separately

| Tool | Role | Upstream terms |
| --- | --- | --- |
| Python 3.11+ | Runs the editor and test suite | [Python license and included notices](https://docs.python.org/3/license.html) |
| Hatchling | Builds the Python package | [Hatchling on PyPI](https://pypi.org/project/hatchling/) |
| uv | Optional environment setup and launch scripts | [uv repository and licenses](https://github.com/astral-sh/uv) |
| Node.js | JavaScript regression and syntax checks | [Node.js license and component notices](https://github.com/nodejs/node/blob/main/LICENSE) |

The [CI workflow](.github/workflows/model-free.yml) uses [actions/checkout](https://github.com/actions/checkout), [actions/setup-python](https://github.com/actions/setup-python) and [actions/setup-node](https://github.com/actions/setup-node). Their licenses are in the respective upstream repositories.

## Optional external software

- **Media conversion.** The pair preparation CLI can invoke a separately supplied, verified FFmpeg and FFprobe installation for PCM24 WAV and FLAC. [FFmpeg licensing](https://ffmpeg.org/legal.html) depends on the build configuration. Check the actual binaries and their accompanying license files.
- **Experimental inference.** The [Vevo2 worker](src/vocal_repairer/adapters/vevo2_fm_worker.py) uses an external [Amphion](https://github.com/open-mmlab/Amphion) installation, Vevo2 model assets, a cached [Whisper](https://github.com/openai/whisper) model, [PyTorch](https://pytorch.org/), [CUDA](https://docs.nvidia.com/cuda/eula/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) and [SoundFile](https://python-soundfile.readthedocs.io/) with [libsndfile](https://libsndfile.github.io/libsndfile/). Review the terms for the exact code, weights and native libraries you obtain. A code license alone does not establish rights to model weights, training data or voices.
- **Runtime profiles.** References to other engines, packages or hashes in compatibility checks, profiles and tests describe external components. They grant no permission to obtain, run or distribute them.

## Rights and redistribution

Use recordings and voice references only with the necessary rights and consent. Check the relevant terms before publishing audio or redistributing any external component. A distribution that adds a runtime, weights, binaries, fonts or recordings needs its own review and any required license texts and notices.

The [MIT License](LICENSE) applies only to authorized original contributions. Copyright (c) 2026 twilightboy0527. Third-party works and material of uncertain provenance are outside this grant and are not authorized for redistribution under it. The license does not cover external models, weights, recordings, datasets, voice rights, trademarks or separately installed tools.

A reference to Vevo2 or its integration does not grant rights to redistribute Amphion, Vevo2 checkpoints, Whisper weights or related assets. Check the terms of each specific version and obtain any necessary permission independently. Runtime manifests and test identifiers are not licenses. Audio created or imported by users is not licensed by this project.
