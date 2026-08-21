"""Conservative customer/agent role resolution."""

from __future__ import annotations

from dataclasses import dataclass

from app.inference.speakers.models import RoleAssignment, SpeakerRole, SpeakerSegment, SpeakerTrack


@dataclass(frozen=True)
class RoleResolutionConfig:
    # Explicit overrides (production metadata / deployment config).
    customer_speaker_id: str | None = None
    agent_speaker_id: str | None = None
    customer_channel_index: int | None = None  # 0 or 1 when channel separation works
    # Soft heuristics — confidence is hard-capped when used.
    allow_longer_talker_heuristic: bool = True
    longer_talker_confidence_cap: float = 0.45
    channel_role_confidence: float = 0.75
    metadata_role_confidence: float = 0.95
    unresolved_confidence: float = 0.2
    # Optional phrase cues (case-insensitive); never sufficient alone for high confidence.
    agent_opening_phrases: tuple[str, ...] = (
        "thank you for calling",
        "how can i help",
        "this is",
        "my name is",
        "speaking with",
    )
    phrase_confidence_cap: float = 0.5


def _speech_seconds_by_speaker(segments: list[SpeakerSegment]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for seg in segments:
        totals[seg.speaker_id] = totals.get(seg.speaker_id, 0.0) + seg.duration
    return totals


def build_tracks(segments: list[SpeakerSegment], roles: RoleAssignment) -> list[SpeakerTrack]:
    totals = _speech_seconds_by_speaker(segments)
    counts: dict[str, int] = {}
    for seg in segments:
        counts[seg.speaker_id] = counts.get(seg.speaker_id, 0) + 1
    tracks: list[SpeakerTrack] = []
    for sid, seconds in totals.items():
        role: SpeakerRole = roles.speaker_roles.get(sid, "unknown")
        conf = 0.0
        if sid == roles.customer_speaker_id:
            conf = roles.role_confidence
            role = "customer"
        elif sid == roles.agent_speaker_id:
            conf = roles.role_confidence
            role = "agent"
        tracks.append(
            SpeakerTrack(
                speaker_id=sid,
                role=role,
                role_confidence=float(conf),
                total_speech_seconds=float(seconds),
                segment_count=int(counts.get(sid, 0)),
            )
        )
    tracks.sort(key=lambda t: t.speaker_id)
    return tracks


def resolve_roles(
    segments: list[SpeakerSegment],
    *,
    config: RoleResolutionConfig | None = None,
    separation_method: str = "none",
) -> RoleAssignment:
    """
    Assign customer/agent roles without fabricating high certainty.

    Priority:
    1. Explicit speaker ids from config/metadata
    2. Explicit customer channel index when channel separation is used
    3. Soft heuristics (longer talker / opening phrases) with hard confidence caps
    4. Unresolved → provisional speaker with low confidence + uncertain=True
    """
    cfg = config or RoleResolutionConfig()
    speaker_ids = sorted({s.speaker_id for s in segments})
    if not speaker_ids:
        return RoleAssignment(
            rationale="no_speaker_segments",
            uncertain=True,
            role_confidence=0.0,
            method="empty",
        )

    # 1) Explicit metadata
    if cfg.customer_speaker_id and cfg.customer_speaker_id in speaker_ids:
        roles = {sid: "other" for sid in speaker_ids}  # type: ignore[var-annotated]
        roles[cfg.customer_speaker_id] = "customer"
        agent = cfg.agent_speaker_id if cfg.agent_speaker_id in speaker_ids else None
        if agent:
            roles[agent] = "agent"
        elif len(speaker_ids) == 2:
            other = next(sid for sid in speaker_ids if sid != cfg.customer_speaker_id)
            roles[other] = "agent"
            agent = other
        return RoleAssignment(
            customer_speaker_id=cfg.customer_speaker_id,
            agent_speaker_id=agent,
            role_confidence=cfg.metadata_role_confidence,
            method="metadata",
            uncertain=False,
            rationale="explicit customer_speaker_id from configuration/metadata",
            speaker_roles=roles,  # type: ignore[arg-type]
        )

    # 2) Channel index mapping
    if (
        separation_method == "channel"
        and cfg.customer_channel_index is not None
        and f"channel_{cfg.customer_channel_index}" in speaker_ids
    ):
        customer = f"channel_{cfg.customer_channel_index}"
        roles = {sid: ("customer" if sid == customer else "agent") for sid in speaker_ids}
        agent = next((sid for sid in speaker_ids if sid != customer), None)
        return RoleAssignment(
            customer_speaker_id=customer,
            agent_speaker_id=agent,
            role_confidence=cfg.channel_role_confidence,
            method="customer_channel_index",
            uncertain=False,
            rationale=f"configured customer_channel_index={cfg.customer_channel_index}",
            speaker_roles=roles,  # type: ignore[arg-type]
        )

    # Phrase cues on segment transcripts (optional soft signal)
    phrase_customer = None
    phrase_agent = None
    if any((s.transcript or "").strip() for s in segments):
        agent_hits: dict[str, int] = {sid: 0 for sid in speaker_ids}
        for seg in segments:
            text = (seg.transcript or "").strip().lower()
            if not text:
                continue
            if any(p in text for p in cfg.agent_opening_phrases):
                agent_hits[seg.speaker_id] = agent_hits.get(seg.speaker_id, 0) + 1
        ranked = sorted(agent_hits.items(), key=lambda kv: kv[1], reverse=True)
        if ranked and ranked[0][1] > 0:
            phrase_agent = ranked[0][0]
            others = [sid for sid in speaker_ids if sid != phrase_agent]
            if len(others) == 1:
                phrase_customer = others[0]

    # 3) Longer-talker heuristic (soft)
    totals = _speech_seconds_by_speaker(segments)
    longer = max(speaker_ids, key=lambda sid: totals.get(sid, 0.0))
    shorter = min(speaker_ids, key=lambda sid: totals.get(sid, 0.0))

    if phrase_customer and phrase_agent and phrase_customer != phrase_agent:
        roles = {sid: "other" for sid in speaker_ids}
        roles[phrase_customer] = "customer"
        roles[phrase_agent] = "agent"
        return RoleAssignment(
            customer_speaker_id=phrase_customer,
            agent_speaker_id=phrase_agent,
            role_confidence=min(cfg.phrase_confidence_cap, 0.5),
            method="transcript_phrase_cues",
            uncertain=True,
            rationale="soft agent-opening phrase cues; confidence capped",
            speaker_roles=roles,  # type: ignore[arg-type]
        )

    if cfg.allow_longer_talker_heuristic and len(speaker_ids) >= 2:
        roles = {sid: "other" for sid in speaker_ids}
        roles[longer] = "customer"
        roles[shorter] = "agent"
        return RoleAssignment(
            customer_speaker_id=longer,
            agent_speaker_id=shorter,
            role_confidence=min(cfg.longer_talker_confidence_cap, 0.45),
            method="longer_talker_heuristic",
            uncertain=True,
            rationale=(
                "provisional: longer talk-time treated as customer with low confidence; "
                "not metadata-backed"
            ),
            speaker_roles=roles,  # type: ignore[arg-type]
        )

    # 4) Unresolved single speaker / insufficient evidence
    only = speaker_ids[0]
    return RoleAssignment(
        customer_speaker_id=only,
        agent_speaker_id=None,
        role_confidence=cfg.unresolved_confidence,
        method="unresolved_provisional",
        uncertain=True,
        rationale="could not reliably resolve customer vs agent; provisional single-speaker assignment",
        speaker_roles={only: "unknown"},
    )
