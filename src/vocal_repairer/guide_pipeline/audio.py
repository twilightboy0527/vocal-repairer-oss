from __future__ import annotations

from array import array

from ..audio import PCM16Audio, _blend_alpha, _clamp_int16, _round_half_even
from ..domain import RepairSpans, SampleSpan
from ..errors import ValidationError


def blend_envelope_weight(
    project_sample: int,
    *,
    semantic_span: SampleSpan,
    render_span: SampleSpan,
    blend_span: SampleSpan,
) -> tuple[int, int]:
    """Return the deterministic rational blend weight for one project sample.

    The definition deliberately matches the Phase 1 Candidate compositor. A
    fade shoulder starts and ends at zero, while every sample in the semantic
    span has full weight. If a semantic boundary is also a blend boundary,
    there is no shoulder on that side and semantic full weight takes priority.
    """

    if isinstance(project_sample, bool) or not isinstance(project_sample, int):
        raise ValidationError("project_sample must be an integer")
    spans = RepairSpans(
        semantic_span=semantic_span,
        render_span=render_span,
        blend_span=blend_span,
    )
    return _blend_alpha(project_sample, spans)


def apply_delta_reinsertion(
    original_audio: PCM16Audio,
    original_estimated_lead: PCM16Audio,
    repaired_lead: PCM16Audio,
    *,
    semantic_span: SampleSpan,
    render_span: SampleSpan,
    blend_span: SampleSpan,
    original_audio_span: SampleSpan,
) -> PCM16Audio:
    """Reinsert only the repaired-lead delta into the untouched original.

    ``original_audio`` is X, ``original_estimated_lead`` is L_hat, and
    ``repaired_lead`` is L_repaired in::

        Y = X + w(t) * (L_repaired - L_hat)

    The two lead inputs are render-local and must each have exactly
    ``render_span.length`` frames. ``original_audio_span`` explicitly maps X
    onto the project timeline, allowing X to be either a full-project buffer
    or a render-local buffer without guessing from its length. All inputs must
    already have identical sample rates and channel layouts; this pure stage
    never resamples, downmixes, or upmixes.

    A new PCM buffer is returned. Samples outside ``blend_span`` remain copied
    bit-for-bit from X, and saturated int16 arithmetic prevents wraparound.
    """

    spans = RepairSpans(
        semantic_span=semantic_span,
        render_span=render_span,
        blend_span=blend_span,
    )
    _validate_audio_contract(
        original_audio=original_audio,
        original_estimated_lead=original_estimated_lead,
        repaired_lead=repaired_lead,
        original_audio_span=original_audio_span,
        spans=spans,
    )

    output = array("h", original_audio.samples)
    channels = original_audio.channels
    for project_sample in range(blend_span.start_sample, blend_span.end_sample):
        weight_numerator, weight_denominator = _blend_alpha(project_sample, spans)
        if weight_numerator <= 0:
            continue
        original_frame = project_sample - original_audio_span.start_sample
        lead_frame = project_sample - render_span.start_sample
        for channel in range(channels):
            original_index = original_frame * channels + channel
            lead_index = lead_frame * channels + channel
            delta = repaired_lead.samples[lead_index] - original_estimated_lead.samples[lead_index]
            weighted_delta = _round_half_even(delta * weight_numerator, weight_denominator)
            output[original_index] = _clamp_int16(original_audio.samples[original_index] + weighted_delta)

    return PCM16Audio(original_audio.sample_rate, channels, output)


def _validate_audio_contract(
    *,
    original_audio: PCM16Audio,
    original_estimated_lead: PCM16Audio,
    repaired_lead: PCM16Audio,
    original_audio_span: SampleSpan,
    spans: RepairSpans,
) -> None:
    if original_audio.frame_count != original_audio_span.length:
        raise ValidationError("original_audio frame count must equal original_audio_span length")
    if not original_audio_span.contains(spans.render_span):
        raise ValidationError("original_audio_span must contain render_span")

    for field, lead in (
        ("original_estimated_lead", original_estimated_lead),
        ("repaired_lead", repaired_lead),
    ):
        if lead.sample_rate != original_audio.sample_rate:
            raise ValidationError(f"{field} sample rate must match original_audio")
        if lead.channels != original_audio.channels:
            raise ValidationError(f"{field} channels must match original_audio")
        if lead.frame_count != spans.render_span.length:
            raise ValidationError(f"{field} frame count must equal render_span length")
