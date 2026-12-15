# Vocal Repairer · private RC2

This source review package uses the existing 0.1.0 version. It is not a published release. See [English](README.md) or [日本語](README.ja.md) for the manual editing workflow.

## Changes from RC1

- Choose English or Japanese on the toolbar. The first-run guide introduces a manual edit without a model. A language change keeps the current range and typed labels. Some diagnostics include the original technical text.
- Select one second at the playhead and refine the endpoints by keyboard. Space respects focused controls. Undo while typing stays in the input. Temporary messages no longer block dragging on small screens.
- The distribution restores five portable test modules, 80 cases in total. Additional tests cover translation, keyboard selection readiness, boundary steps, cancellation and clipping. The mixer is unchanged.
- Windows tests are gated by a 30-case inventory. The manual workflow must run before Windows qualification can be claimed. A mock-launch test may use an inert local executable fixture to check file retention. External media tools still require separate qualification.

## Retained from RC1

- Zoom to a selection, read adaptive timing labels, and return to the full track without another waveform download. Fine detail is a peak summary over at most 10,000 buckets. Use audition to check transitions.
- Sparse edits no longer scan untouched gaps. The mixer retains integer rounding and the overlapping blend rules. The intended output is bit-identical to the previous mixer.
- Revision files use exclusive creation. If the project cache becomes unreadable, the editor reopens the committed history and attempts a cache repair. An unreadable history index still requires a known-good backup. If storage reports a sync failure, reopen and check the last edit before retrying it.
- Malformed local request headers fail early. Duplicate adapter IDs are rejected before another runtime probe. No model is installed or enabled.

## Review boundary

The source kit includes the manual editor, model-free tests, synthetic fixtures, validation schemas, and runtime specifications. Private historical reports, recording-specific case suites and their evaluation records, personal scripts, project stores, audio, model weights and Git history are excluded. The repository's broader regression run is tracked separately. Identifiers and hashes used by safety checks remain in code and specifications. Confirm redistribution rights for those references, documentation and fixtures before release.

Review [third-party notices](THIRD_PARTY_NOTICES.md) and the [license proposal](LICENSE.proposed.md). The owner must approve the actual license and authorship, then update package metadata. Verify Windows CI and manual audio I/O on a supported machine before making cross-platform support claims. Never publish the development checkout as-is.
