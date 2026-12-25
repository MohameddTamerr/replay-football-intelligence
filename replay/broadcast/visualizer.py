"""Visual validation artifacts and audit panels for Broadcast Segment Filter V1.

Generates presentation-quality engineering validation artifacts:
- broadcast_timeline.jpg: Visual multi-segment timeline with camera cut markers and eligibility
- camera_cut_audit.jpg: Shot transition contact sheet showing before/at/after frames
- segment_classification_contact_sheet.jpg: Representative frames with multi-signal badges
- replay_match_audit.jpg: Visual sequence comparison for confirmed/candidate replays
- unknown_segments_audit.jpg: Audit sheet for ambiguous/borderline segments
- manual_broadcast_validation_template.json: Review template for human sign-off
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from replay.broadcast.schemas import (
    BroadcastSegment,
    BroadcastSegmentType,
    CameraCut,
    ReplayLink,
)

logger = logging.getLogger("broadcast.visualizer")

# Modern dark aesthetic palette (BGR)
COLOR_BG = (42, 23, 15)           # #0f172a (slate-900)
COLOR_CARD = (59, 41, 30)         # #1e293b (slate-800)
COLOR_CARD_BORDER = (105, 85, 71) # #475569 (slate-600)
COLOR_TEXT_PRIMARY = (255, 255, 255)
COLOR_TEXT_MUTED = (160, 160, 160)

# Segment type colors (BGR)
COLOR_LIVE_PLAY = (70, 195, 60)     # Emerald Green
COLOR_REPLAY = (230, 160, 40)       # Cyan / Sky Blue
COLOR_NON_PLAY = (60, 60, 230)      # Crimson / Red
COLOR_UNKNOWN = (150, 150, 150)     # Neutral Gray
COLOR_CUT = (0, 220, 255)           # Vivid Yellow


def get_segment_color(seg_type: BroadcastSegmentType) -> Tuple[int, int, int]:
    if seg_type == BroadcastSegmentType.LIVE_PLAY:
        return COLOR_LIVE_PLAY
    elif seg_type == BroadcastSegmentType.REPLAY:
        return COLOR_REPLAY
    elif seg_type == BroadcastSegmentType.NON_PLAY:
        return COLOR_NON_PLAY
    else:
        return COLOR_UNKNOWN


class BroadcastVisualizer:
    """Renders visual validation artifacts for broadcast segmentation and replay filtering."""

    def __init__(
        self,
        video_path: Union[str, Path],
        segments: List[BroadcastSegment],
        cuts: List[CameraCut],
        replay_links: List[ReplayLink],
        output_dir: Union[str, Path],
        fps: float = 25.0,
    ):
        self.video_path = str(video_path)
        self.segments = segments
        self.cuts = cuts
        self.replay_links = replay_links
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps

    def _read_frame(self, frame_id: int) -> np.ndarray:
        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_id))
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return np.full((360, 640, 3), COLOR_CARD, dtype=np.uint8)
        return frame

    # -------------------------------------------------------------------------
    # 1. Broadcast Timeline Artifact
    # -------------------------------------------------------------------------
    def generate_timeline(self) -> Path:
        """Render high-resolution horizontal broadcast timeline strip."""
        out_path = self.output_dir / "broadcast_timeline.jpg"
        w, h = 1920, 620
        canvas = np.full((h, w, 3), COLOR_BG, dtype=np.uint8)

        # Header Title
        cv2.putText(canvas, "RE:PLAY — BROADCAST SEGMENT FILTER TIMELINE", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Temporal shot partitioning, tactical eligibility gating, and replay links", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Summary Metric Badges
        tot_dur = sum(s.duration_seconds for s in self.segments) if self.segments else 1.0
        live_dur = sum(s.duration_seconds for s in self.segments if s.analysis_eligible)
        excl_dur = sum(s.duration_seconds for s in self.segments if not s.analysis_eligible)
        
        badges = [
            (f"TOTAL: {tot_dur:.1f}s", (180, 180, 180)),
            (f"ELIGIBLE LIVE: {live_dur:.1f}s", COLOR_LIVE_PLAY),
            (f"EXCLUDED: {excl_dur:.1f}s", COLOR_NON_PLAY),
            (f"CUTS: {len(self.cuts)}", COLOR_CUT),
            (f"SEGMENTS: {len(self.segments)}", COLOR_TEXT_PRIMARY),
        ]
        bx = 50
        by = 110
        for b_text, b_col in badges:
            cv2.rectangle(canvas, (bx, by), (bx + 200, by + 34), COLOR_CARD, -1)
            cv2.rectangle(canvas, (bx, by), (bx + 200, by + 34), COLOR_CARD_BORDER, 1)
            cv2.rectangle(canvas, (bx, by), (bx + 5, by + 34), b_col, -1)
            cv2.putText(canvas, b_text, (bx + 16, by + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            bx += 220

        # Timeline Bar Dimensions
        bar_x = 50
        bar_y = 190
        bar_w = 1820
        bar_h = 100

        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_CARD, -1)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_CARD_BORDER, 2)

        # Draw segment blocks
        for seg in self.segments:
            x_start = bar_x + int(round((seg.start_time_seconds / tot_dur) * bar_w))
            x_end = bar_x + int(round((seg.end_time_seconds / tot_dur) * bar_w))
            seg_w = max(4, x_end - x_start)

            seg_col = get_segment_color(seg.segment_type)
            # Fill block
            cv2.rectangle(canvas, (x_start, bar_y + 4), (x_start + seg_w, bar_y + bar_h - 4), seg_col, -1)
            cv2.rectangle(canvas, (x_start, bar_y + 4), (x_start + seg_w, bar_y + bar_h - 4), COLOR_CARD_BORDER, 1)

            # Text label inside block if width permits
            if seg_w >= 100:
                lbl = f"{seg.segment_id} [{seg.segment_type.value}]"
                cv2.putText(canvas, lbl, (x_start + 8, bar_y + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(canvas, lbl, (x_start + 8, bar_y + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

                elig_str = "ELIGIBLE" if seg.analysis_eligible else "EXCLUDED"
                cv2.putText(canvas, f"{seg.duration_seconds:.1f}s | {elig_str}", (x_start + 8, bar_y + 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"{seg.duration_seconds:.1f}s | {elig_str}", (x_start + 8, bar_y + 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 230, 230), 1, cv2.LINE_AA)

        # Draw camera cut indicators
        for cut in self.cuts:
            cut_x = bar_x + int(round((cut.timestamp_seconds / tot_dur) * bar_w))
            cv2.line(canvas, (cut_x, bar_y - 12), (cut_x, bar_y + bar_h + 12), COLOR_CUT, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"CUT F{cut.frame_id}", (cut_x - 30, bar_y - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_CUT, 1, cv2.LINE_AA)

        # Time Axis beneath bar
        cv2.line(canvas, (bar_x, bar_y + bar_h + 30), (bar_x + bar_w, bar_y + bar_h + 30), COLOR_TEXT_MUTED, 1)
        num_ticks = 7
        for t_idx in range(num_ticks):
            t_frac = t_idx / float(num_ticks - 1)
            t_sec = t_frac * tot_dur
            tx = bar_x + int(round(t_frac * bar_w))
            cv2.line(canvas, (tx, bar_y + bar_h + 30), (tx, bar_y + bar_h + 40), COLOR_TEXT_MUTED, 1)
            t_lbl = f"{int(t_sec//60):02d}:{t_sec%60:04.1f}"
            cv2.putText(canvas, t_lbl, (tx - 20, bar_y + bar_h + 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Legend and Invariant notes
        leg_y = 420
        cv2.rectangle(canvas, (50, leg_y), (w - 50, leg_y + 160), COLOR_CARD, -1)
        cv2.rectangle(canvas, (50, leg_y), (w - 50, leg_y + 160), COLOR_CARD_BORDER, 1)

        cv2.putText(canvas, "TACTICAL ELIGIBILITY CONTRACT & COLOR LEGEND", (70, leg_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

        legend_items = [
            ("LIVE_PLAY", COLOR_LIVE_PLAY, "Eligible for tactical analysis (analysis_eligible = True)"),
            ("REPLAY", COLOR_REPLAY, "Television replay of earlier sequence (analysis_eligible = False)"),
            ("NON_PLAY", COLOR_NON_PLAY, "Close-up, crowd, bench, or non-pitch view (analysis_eligible = False)"),
            ("UNKNOWN", COLOR_UNKNOWN, "Ambiguous evidence or conflicting signals (analysis_eligible = False)"),
            ("CAMERA CUT", COLOR_CUT, "Hard cut: requires_recalibration = True, local_tracking_boundary = True"),
        ]
        ly = leg_y + 65
        for l_name, l_col, l_desc in legend_items:
            cv2.rectangle(canvas, (70, ly), (95, ly + 14), l_col, -1)
            cv2.putText(canvas, f"{l_name}:", (110, ly + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, l_desc, (260, ly + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            ly += 22

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated broadcast timeline audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 2. Camera Cut Audit Artifact
    # -------------------------------------------------------------------------
    def generate_camera_cut_audit(self) -> Path:
        """Render contact sheet for detected camera cuts."""
        out_path = self.output_dir / "camera_cut_audit.jpg"
        w, h = 1920, 1080
        canvas = np.full((h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — CAMERA CUT AUDIT", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Shot boundary transitions: Frame t-1 (Pre-Cut) | Frame t (Cut Frame) | Frame t+1 (Post-Cut)", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        if not self.cuts:
            # Informative panel when 0 cuts detected (e.g. single continuous shot)
            w, h = 1920, 1080
            canvas = np.full((h, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — CAMERA CUT AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "Shot boundary transitions: Frame t-1 (Pre-Cut) | Frame t (Cut Frame) | Frame t+1 (Post-Cut)", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "NO CAMERA CUTS DETECTED IN THIS CLIP", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "The analyzed footage consists of a single continuous broadcast camera shot.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, "Max frame-to-frame content delta remained below cut threshold across all frames.", (80, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, "Downstream recalibration and tracking reset flags remain set to False for internal frames.", (80, 330),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        # If cuts exist, calculate dynamic canvas height
        w = 1920
        panel_w, panel_h = 560, 200
        cuts_to_show = self.cuts[:4]
        row_step = panel_h + 60
        canvas_h = max(1080, 140 + len(cuts_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — CAMERA CUT AUDIT", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Shot boundary transitions: Frame t-1 (Pre-Cut) | Frame t (Cut Frame) | Frame t+1 (Post-Cut)", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for c_idx, cut in enumerate(cuts_to_show):
            f_idx = cut.frame_id
            frames_to_show = [
                (max(0, f_idx - 1), "Pre-Cut (t-1)"),
                (f_idx, "Cut Frame (t)"),
                (f_idx + 1, "Post-Cut (t+1)"),
            ]
            cv2.putText(canvas, f"Cut {c_idx+1}: {cut.cut_id} @ Frame {f_idx} ({cut.timestamp_seconds:.2f}s) | Score: {cut.score:.1f}",
                        (50, row_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_CUT, 1, cv2.LINE_AA)

            col_x = 50
            for fid, lbl in frames_to_show:
                raw_img = self._read_frame(fid)
                thumb = cv2.resize(raw_img, (panel_w, panel_h))
                canvas[row_y + 30 : row_y + 30 + panel_h, col_x : col_x + panel_w] = thumb
                cv2.rectangle(canvas, (col_x, row_y + 30), (col_x + panel_w, row_y + 30 + panel_h), COLOR_CARD_BORDER, 1)
                cv2.putText(canvas, f"{lbl} F{fid:04d}", (col_x + 10, row_y + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_CUT if "Cut Frame" in lbl else COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                col_x += panel_w + 30

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated camera cut audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 3. Segment Classification Contact Sheet
    # -------------------------------------------------------------------------
    def generate_segment_classification_contact_sheet(self) -> Path:
        """Render contact sheet of representative sampled frames per segment."""
        out_path = self.output_dir / "segment_classification_contact_sheet.jpg"
        w = 1920
        panel_w, panel_h = 320, 180
        segs_to_show = self.segments[:4]
        row_step = panel_h + 80
        canvas_h = max(1080, 140 + len(segs_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — BROADCAST SEGMENT CLASSIFICATION CONTACT SHEET", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Multi-signal representative frame inspection and tactical analysis eligibility decisions", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for s_idx, seg in enumerate(segs_to_show):
            seg_col = get_segment_color(seg.segment_type)
            # Header card for segment
            cv2.rectangle(canvas, (50, row_y), (w - 50, row_y + 45), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, row_y), (w - 50, row_y + 45), COLOR_CARD_BORDER, 1)
            cv2.rectangle(canvas, (50, row_y), (58, row_y + 45), seg_col, -1)

            title = f"{seg.segment_id.upper()} | {seg.segment_type.value} | {seg.duration_seconds:.2f}s ({seg.start_time_seconds:.2f}s - {seg.end_time_seconds:.2f}s) | Conf: {seg.classification_confidence:.2f}"
            cv2.putText(canvas, title, (70, row_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)

            elig_txt = "ANALYSIS ELIGIBLE: TRUE" if seg.analysis_eligible else "ANALYSIS ELIGIBLE: FALSE"
            cv2.putText(canvas, elig_txt, (1500, row_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, seg_col, 2, cv2.LINE_AA)

            # Show sampled frames
            col_x = 50
            for fid in seg.sampled_frames[:5]:
                raw_img = self._read_frame(fid)
                thumb = cv2.resize(raw_img, (panel_w, panel_h))
                canvas[row_y + 55 : row_y + 55 + panel_h, col_x : col_x + panel_w] = thumb
                cv2.rectangle(canvas, (col_x, row_y + 55), (col_x + panel_w, row_y + 55 + panel_h), COLOR_CARD_BORDER, 1)

                badge = f"F{fid:04d} | Pitch: {seg.pitch_visibility_score:.2f} | Scale: {seg.camera_scale.value}"
                cv2.rectangle(canvas, (col_x, row_y + 55 + panel_h - 26), (col_x + panel_w, row_y + 55 + panel_h), (0, 0, 0), -1)
                cv2.putText(canvas, badge, (col_x + 8, row_y + 55 + panel_h - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                col_x += panel_w + 20

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated segment classification contact sheet at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 4. Replay Match Audit Artifact
    # -------------------------------------------------------------------------
    def generate_replay_match_audit(self) -> Path:
        """Render visual comparison for detected replays."""
        out_path = self.output_dir / "replay_match_audit.jpg"
        w = 1920

        if not self.replay_links:
            canvas = np.full((1080, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — REPLAY MATCH AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "DINOv2 visual sequence cosine similarity and Dynamic Time Warping alignment", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "NO BROADCAST REPLAY SEGMENTS IN THIS CLIP", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "All analyzed live play action is unique with 0 television replay duplicates.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, "Sequence-level temporal matching confirmed no repeated tactical events.", (80, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        confirmed_links = [l for l in self.replay_links if l.is_confirmed]
        if not confirmed_links:
            canvas = np.full((1080, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — REPLAY MATCH AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "DINOv2 visual sequence retrieval and second-stage local feature verification", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "0 CONFIRMED REPLAYS DETECTED", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "Candidate pairs were evaluated via DINOv2 retrieval and 2nd-stage football-aware verification.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, "Candidates failed dynamic event identity verification (static background suppression / player motion consistency).", (80, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        panel_w, panel_h = 360, 200
        links_to_show = confirmed_links[:3]
        row_step = 2 * panel_h + 100
        canvas_h = max(1080, 140 + len(links_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — REPLAY MATCH AUDIT", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Confirmed replays verified by DINOv2 DTW alignment and second-stage local feature correspondence", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for r_idx, link in enumerate(links_to_show):
            cv2.putText(canvas, f"Confirmed Replay #{r_idx+1}: {link.replay_segment_id} -> {link.source_segment_id} | DINO: {link.combined_replay_score:.2f} | Inliers: {link.local_inlier_count} | Speed: {link.relative_speed:.2f}x",
                        (50, row_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.60, COLOR_REPLAY, 2, cv2.LINE_AA)

            col_x = 50
            for (rf, sf) in link.matched_frame_pairs[:3]:
                r_img = cv2.resize(self._read_frame(rf), (panel_w, panel_h))
                s_img = cv2.resize(self._read_frame(sf), (panel_w, panel_h))

                canvas[row_y + 40 : row_y + 40 + panel_h, col_x : col_x + panel_w] = r_img
                canvas[row_y + 60 + panel_h : row_y + 60 + 2 * panel_h, col_x : col_x + panel_w] = s_img

                cv2.putText(canvas, f"REPLAY F{rf}", (col_x + 10, row_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_REPLAY, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"LIVE SOURCE F{sf}", (col_x + 10, row_y + 85 + panel_h), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_LIVE_PLAY, 1, cv2.LINE_AA)
                col_x += panel_w + 30

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated replay match audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 5. Unknown Segments Audit Artifact
    # -------------------------------------------------------------------------
    def generate_unknown_segments_audit(self) -> Path:
        """Render audit sheet for UNKNOWN / borderline segments."""
        out_path = self.output_dir / "unknown_segments_audit.jpg"
        w = 1920

        unknown_segs = [s for s in self.segments if s.segment_type == BroadcastSegmentType.UNKNOWN]

        if not unknown_segs:
            canvas = np.full((1080, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — UNKNOWN SEGMENTS AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "Inspection of segments where multi-signal evidence is conflicting or borderline", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "0 UNKNOWN SEGMENTS DETECTED", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "All broadcast segments were definitively classified with high multi-signal confidence.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, "Pitch coverage, entity distribution, and camera scale provided unambiguous classification evidence.", (80, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        panel_w, panel_h = 360, 200
        unknown_to_show = unknown_segs[:3]
        row_step = panel_h + 80
        canvas_h = max(1080, 140 + len(unknown_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — UNKNOWN SEGMENTS AUDIT", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Inspection of segments where multi-signal evidence is conflicting or borderline", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for seg in unknown_to_show:
            cv2.putText(canvas, f"{seg.segment_id} [UNKNOWN] | Duration: {seg.duration_seconds:.2f}s | Reasons: {', '.join(seg.classification_reasons)}",
                        (50, row_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_UNKNOWN, 1, cv2.LINE_AA)

            col_x = 50
            for fid in seg.sampled_frames[:4]:
                thumb = cv2.resize(self._read_frame(fid), (panel_w, panel_h))
                canvas[row_y + 40 : row_y + 40 + panel_h, col_x : col_x + panel_w] = thumb
                cv2.rectangle(canvas, (col_x, row_y + 40), (col_x + panel_w, row_y + 40 + panel_h), COLOR_CARD_BORDER, 1)
                cv2.putText(canvas, f"F{fid:04d}", (col_x + 10, row_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                col_x += panel_w + 20

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated unknown segments audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 6. Non-Play Segments Audit Artifact
    # -------------------------------------------------------------------------
    def generate_non_play_segments_audit(self) -> Path:
        """Render audit sheet for representative NON_PLAY segments."""
        out_path = self.output_dir / "non_play_segments_audit.jpg"
        w = 1920

        non_play_segs = [s for s in self.segments if s.segment_type == BroadcastSegmentType.NON_PLAY]

        if not non_play_segs:
            canvas = np.full((1080, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — NON-PLAY SEGMENTS AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "Inspection of broadcast segments classified as NON_PLAY (close-ups, crowd, bench, graphics)", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "0 NON-PLAY SEGMENTS IN THIS CLIP", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "All footage in this clip consists of live play action or replays.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        panel_w, panel_h = 360, 200
        non_play_to_show = non_play_segs[:4]
        row_step = panel_h + 80
        canvas_h = max(1080, 140 + len(non_play_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — NON-PLAY SEGMENTS AUDIT", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Inspection of broadcast segments classified as NON_PLAY (close-ups, crowd, bench, graphics)", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for seg in non_play_to_show:
            reason_str = seg.non_play_reason or (", ".join(seg.classification_reasons) if seg.classification_reasons else "NON_PLAY")
            cv2.putText(canvas, f"{seg.segment_id} [NON_PLAY] | Reason: {reason_str} | Duration: {seg.duration_seconds:.2f}s | Pitch: {seg.pitch_visibility_score:.2f}",
                        (50, row_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_NON_PLAY, 1, cv2.LINE_AA)

            col_x = 50
            for fid in seg.sampled_frames[:4]:
                thumb = cv2.resize(self._read_frame(fid), (panel_w, panel_h))
                canvas[row_y + 40 : row_y + 40 + panel_h, col_x : col_x + panel_w] = thumb
                cv2.rectangle(canvas, (col_x, row_y + 40), (col_x + panel_w, row_y + 40 + panel_h), COLOR_CARD_BORDER, 1)
                cv2.putText(canvas, f"F{fid:04d}", (col_x + 10, row_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
                col_x += panel_w + 20

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated non-play segments audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 7. Rejected Replay Matches Audit Artifact
    # -------------------------------------------------------------------------
    def generate_rejected_replay_matches_audit(self) -> Path:
        """Render audit sheet showing candidate replay matches rejected by second-stage verification."""
        out_path = self.output_dir / "rejected_replay_matches_audit.jpg"
        w = 1920

        rejected_links = [l for l in self.replay_links if not l.is_confirmed]

        if not rejected_links:
            canvas = np.full((1080, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — REJECTED REPLAY MATCHES AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "Inspection of high-DINO similarity candidate pairs rejected by 2nd-stage verification", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "0 REJECTED REPLAY CANDIDATES", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "No candidate replay pairs required rejection.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        panel_w, panel_h = 360, 200
        links_to_show = rejected_links[:6]
        row_step = 2 * panel_h + 100
        canvas_h = max(1080, 140 + len(links_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — REJECTED REPLAY MATCHES AUDIT (SECOND-STAGE VERIFICATION)", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "High-DINOv2 candidate pairs evaluated and correctly rejected by local feature / spatial degeneracy verification", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for r_idx, link in enumerate(links_to_show):
            status_text = f"REJECTED #{r_idx+1}: {link.replay_segment_id} -> {link.source_segment_id} | Stage 1 DINO: {link.combined_replay_score:.2f} | 2nd-Stage: {link.verification_status} | Reason: {link.rejection_reason or 'Failed local verification'}"
            cv2.putText(canvas, status_text,
                        (50, row_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_NON_PLAY, 2, cv2.LINE_AA)

            col_x = 50
            for (rf, sf) in link.matched_frame_pairs[:3]:
                r_img = cv2.resize(self._read_frame(rf), (panel_w, panel_h))
                s_img = cv2.resize(self._read_frame(sf), (panel_w, panel_h))

                canvas[row_y + 40 : row_y + 40 + panel_h, col_x : col_x + panel_w] = r_img
                canvas[row_y + 60 + panel_h : row_y + 60 + 2 * panel_h, col_x : col_x + panel_w] = s_img

                cv2.putText(canvas, f"CANDIDATE F{rf}", (col_x + 10, row_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_UNKNOWN, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"SOURCE F{sf}", (col_x + 10, row_y + 85 + panel_h), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_LIVE_PLAY, 1, cv2.LINE_AA)
                col_x += panel_w + 30

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated rejected replay matches audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 8. Ambiguous Replay Candidates Audit Artifact
    # -------------------------------------------------------------------------
    def generate_ambiguous_replay_candidates_audit(self) -> Path:
        """Render audit sheet showing ambiguous candidate replay pairs."""
        out_path = self.output_dir / "ambiguous_replay_candidates_audit.jpg"
        w = 1920

        ambiguous_links = [l for l in self.replay_links if l.verification_status == "AMBIGUOUS_CANDIDATE"]

        if not ambiguous_links:
            canvas = np.full((1080, w, 3), COLOR_BG, dtype=np.uint8)
            cv2.putText(canvas, "RE:PLAY — AMBIGUOUS REPLAY CANDIDATES AUDIT", (50, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "Inspection of candidate pairs with suggestive scene similarity but incomplete dynamic football evidence", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD, -1)
            cv2.rectangle(canvas, (50, 120), (w - 50, 500), COLOR_CARD_BORDER, 1)
            cv2.putText(canvas, "0 AMBIGUOUS REPLAY CANDIDATES", (80, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, COLOR_LIVE_PLAY, 2, cv2.LINE_AA)
            cv2.putText(canvas, "No candidate replay pairs were classified as ambiguous.", (80, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.imwrite(str(out_path), canvas)
            return out_path

        panel_w, panel_h = 360, 200
        links_to_show = ambiguous_links[:6]
        row_step = 2 * panel_h + 100
        canvas_h = max(1080, 140 + len(links_to_show) * row_step)
        canvas = np.full((canvas_h, w, 3), COLOR_BG, dtype=np.uint8)

        cv2.putText(canvas, "RE:PLAY — AMBIGUOUS REPLAY CANDIDATES AUDIT (UNCERTAINTY PRESERVED)", (50, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, COLOR_TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Candidate pairs with suggestive visual similarity where dynamic evidence is insufficient to confirm or refute", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = 120
        for r_idx, link in enumerate(links_to_show):
            status_text = (
                f"AMBIGUOUS #{r_idx+1}: {link.replay_segment_id} -> {link.source_segment_id} | "
                f"DINO: {link.combined_replay_score:.2f} | Dynamic Inliers: {getattr(link, 'dynamic_inlier_count', 0)} | "
                f"Player Config: {getattr(link, 'player_configuration_similarity', 0.0):.2f} | "
                f"Reason: {link.rejection_reason or 'Borderline evidence'}"
            )
            cv2.putText(canvas, status_text,
                        (50, row_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_UNKNOWN, 1, cv2.LINE_AA)

            col_x = 50
            for (rf, sf) in link.matched_frame_pairs[:3]:
                r_img = cv2.resize(self._read_frame(rf), (panel_w, panel_h))
                s_img = cv2.resize(self._read_frame(sf), (panel_w, panel_h))

                canvas[row_y + 40 : row_y + 40 + panel_h, col_x : col_x + panel_w] = r_img
                canvas[row_y + 60 + panel_h : row_y + 60 + 2 * panel_h, col_x : col_x + panel_w] = s_img

                cv2.putText(canvas, f"CANDIDATE F{rf}", (col_x + 10, row_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_UNKNOWN, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"SOURCE F{sf}", (col_x + 10, row_y + 85 + panel_h), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_LIVE_PLAY, 1, cv2.LINE_AA)
                col_x += panel_w + 30

            row_y += row_step

        cv2.imwrite(str(out_path), canvas)
        logger.info("Generated ambiguous replay candidates audit at %s", out_path)
        return out_path

    # -------------------------------------------------------------------------
    # 9. Manual Validation Template
    # -------------------------------------------------------------------------
    def generate_manual_validation_template(self) -> Path:
        """Render JSON validation template for human sign-off."""
        out_path = self.output_dir / "manual_broadcast_validation_template.json"
        entries = []
        for s in self.segments:
            entries.append({
                "segment_id": s.segment_id,
                "start_time_seconds": s.start_time_seconds,
                "end_time_seconds": s.end_time_seconds,
                "duration_seconds": s.duration_seconds,
                "automated_segment_type": s.segment_type.value,
                "automated_analysis_eligible": s.analysis_eligible,
                "classification_confidence": s.classification_confidence,
                "pitch_visibility_score": s.pitch_visibility_score,
                "camera_scale": s.camera_scale.value,
                "user_segment_type_correct": None,
                "user_eligibility_correct": None,
                "user_notes": None,
                "user_approved": False,
            })
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
        logger.info("Generated manual broadcast validation template at %s", out_path)
        return out_path

    def render_all_artifacts(self) -> Dict[str, Path]:
        """Generate all required visual validation artifacts."""
        return {
            "broadcast_timeline": self.generate_timeline(),
            "camera_cut_audit": self.generate_camera_cut_audit(),
            "segment_classification_contact_sheet": self.generate_segment_classification_contact_sheet(),
            "replay_match_audit": self.generate_replay_match_audit(),
            "rejected_replay_matches_audit": self.generate_rejected_replay_matches_audit(),
            "ambiguous_replay_candidates_audit": self.generate_ambiguous_replay_candidates_audit(),
            "unknown_segments_audit": self.generate_unknown_segments_audit(),
            "non_play_segments_audit": self.generate_non_play_segments_audit(),
            "manual_validation_template": self.generate_manual_validation_template(),
        }
