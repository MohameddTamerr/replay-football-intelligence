"""Deterministic broadcast segment state machine and orchestration layer.

Enforces strict boundary semantics across camera cuts:
- No tracking continuity across hard camera cuts.
- Mandatory pitch recalibration flag on new shots.
- Absolute enforcement of tactical analysis eligibility invariants:
  LIVE_PLAY -> analysis_eligible = True
  REPLAY, NON_PLAY, UNKNOWN -> analysis_eligible = False
"""

from __future__ import annotations

import logging
from typing import List, Optional
from replay.broadcast.config import BroadcastConfig
from replay.broadcast.schemas import BroadcastSegment, BroadcastSegmentType

logger = logging.getLogger("broadcast.state_machine")


class BroadcastStateMachine:
    """State machine governing broadcast segment state transitions and downstream boundary flags."""

    def __init__(self, config: Optional[BroadcastConfig] = None):
        self.config = config or BroadcastConfig()

    def process_segments(
        self,
        segments: List[BroadcastSegment],
    ) -> List[BroadcastSegment]:
        """Validate and finalize segment sequence consistency."""
        processed: List[BroadcastSegment] = []

        for idx, seg in enumerate(segments):
            # Invariant 1: Downstream eligibility gating
            if seg.segment_type == BroadcastSegmentType.LIVE_PLAY:
                seg.analysis_eligible = True
            else:
                seg.analysis_eligible = False

            # Invariant 2: Camera cut operational boundaries
            # Cuts strictly forbid tracking continuity and trigger recalibration
            if seg.camera_cut_before:
                seg.requires_recalibration = True
                seg.local_tracking_boundary = True
            elif idx == 0:
                # Video start is an initial boundary
                seg.requires_recalibration = True
                seg.local_tracking_boundary = True
            else:
                seg.requires_recalibration = False
                seg.local_tracking_boundary = False

            processed.append(seg)

        return processed
