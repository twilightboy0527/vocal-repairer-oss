from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

from .project_store import ProjectStore
from .server import create_server
from .audio_pair import prepare_canonical_pair
from .domain import CANONICAL_SAMPLE_RATES, SampleSpan
from .errors import VocalRepairerError
from .generation.media_tools import MediaToolFailure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vocal Repairer offline-first local Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="bind address; loopback by default")
    parser.add_argument("--port", type=int, default=8765, help="local HTTP port")
    parser.add_argument("--data-dir", type=Path, default=Path(".local-data"), help="project data directory")
    parser.add_argument("--open", action="store_true", help="open the local UI in the default browser")
    parser.add_argument("--vevo2-runtime-root", type=Path,
                        help="opt-in existing isolated Vevo2 POC root; per-attempt UI consent required")
    commands = parser.add_subparsers(dest="command")
    pair = commands.add_parser("canonicalize-pair", help="prepare explicit human-selected GUIDE/TARGET ranges")
    pair.add_argument("--case-id", required=True)
    for role in ("guide", "target"):
        pair.add_argument(f"--{role}", type=Path, required=True)
        pair.add_argument(f"--{role}-start", type=int, required=True, help="source start frame (inclusive)")
        pair.add_argument(f"--{role}-end", type=int, required=True, help="source end frame (exclusive)")
    pair.add_argument("--canonical-sample-rate", type=int, choices=sorted(CANONICAL_SAMPLE_RATES), required=True)
    pair.add_argument("--output-dir", type=Path, required=True, help="new output directory; never overwrite")
    pair.add_argument("--media-profile", type=Path, help="qualified FFmpeg profile for FLAC/PCM24")
    pair.add_argument("--media-root", type=Path, help="explicit existing media tool installation")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "canonicalize-pair":
        try:
            runner = None
            if bool(args.media_profile) != bool(args.media_root):
                raise ValueError("--media-profile and --media-root must be supplied together")
            if args.media_profile:
                from .generation.media_tools import MediaToolProfile, QualifiedMediaToolRunner

                runner = QualifiedMediaToolRunner(
                    MediaToolProfile.from_json_bytes(args.media_profile.read_bytes()), args.media_root.resolve(strict=True),
                )
            pair, paths = prepare_canonical_pair(
                case_id=args.case_id, guide_path=args.guide, target_path=args.target,
                guide_range=SampleSpan(args.guide_start, args.guide_end),
                target_range=SampleSpan(args.target_start, args.target_end),
                canonical_sample_rate=args.canonical_sample_rate, output_directory=args.output_dir,
                media_runner=runner,
            )
            print(json.dumps({"case_id": pair.manifest["case_id"], "artifacts": {k: str(v) for k, v in paths.items()}},
                             ensure_ascii=False))
            return 0
        except (VocalRepairerError, MediaToolFailure, OSError, ValueError) as exc:
            print(f"canonicalize-pair: {exc}", file=sys.stderr)
            return 2
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("Vocal Repairer only permits loopback host binding")
    store = ProjectStore(args.data_dir)
    server = create_server(store, host=args.host, port=args.port,
                           vevo2_runtime_root=args.vevo2_runtime_root)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"Vocal Repairer v0.1: {url}")
    print(f"Project data: {args.data_dir.resolve()}")
    print("Production model execution: disabled")
    print("Vevo2 isolated experiments: " + ("opt-in via UI" if args.vevo2_runtime_root else "disabled"))
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nStopping Vocal Repairer")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
