"""Calibration sequence runner, temporal stability metrics, and artifact generators."""

from __future__ import annotations
import csv
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None

from replay.calibration.base import BaseCalibrator
from replay.calibration.pitch_model import PitchModel
from replay.calibration.visualizer import (
    create_calibration_contact_sheet,
    create_topdown_contact_sheet,
    draw_pitch_overlay,
)
from replay.core.exceptions import ReplayError
from replay.data.frame import VideoFrame
from replay.data.video_reader import VideoReader
from replay.schemas.calibration import CalibrationResult

logger = logging.getLogger(__name__)


class CalibrationSequenceRunner:
    """Orchestrates temporal sequence calibration, metrics extraction, and validation artifacts."""

    def __init__(
        self,
        calibrator: BaseCalibrator,
        pitch_model: Optional[PitchModel] = None,
    ):
        self.calibrator = calibrator
        self.pitch_model = pitch_model or PitchModel()

    def calibrate_video(
        self,
        video_reader: VideoReader,
        target_fps: float = 2.0,
        interpolate_missing: bool = False,
        max_interpolation_gap: int = 5,
    ) -> Tuple[List[CalibrationResult], Dict[str, Any]]:
        """Run calibration across source video at specified sampling framerate."""
        t0 = time.time()
        results: List[CalibrationResult] = []

        vpath = getattr(video_reader, "path", getattr(video_reader, "video_path", None))
        if hasattr(self.calibrator, "calibrate_video_frames") and vpath is not None:
            fps = getattr(video_reader, "fps", 25.0)
            frame_cnt = getattr(video_reader, "frame_count", 0)
            step = max(1, int(round(fps / target_fps)))
            sample_frame_indices = list(range(0, frame_cnt, step))
            results = self.calibrator.calibrate_video_frames(vpath, sample_frame_indices)
        else:
            frame_count = 0
            for vf in video_reader.iter_frames(sample_fps=target_fps):
                frame_count += 1
                res = self.calibrator.calibrate_frame(
                    vf,
                    frame_id=vf.frame_id,
                    timestamp_ms=vf.timestamp_ms,
                )
                results.append(res)

        total_runtime = max(0.001, time.time() - t0)

        # Optional linear homography interpolation between valid bounds
        if interpolate_missing and len(results) > 1:
            results = self._interpolate_gaps(results, max_gap=max_interpolation_gap)

        metrics = self.compute_sequence_metrics(results, total_runtime, target_fps)
        return results, metrics

    def compute_sequence_metrics(
        self,
        results: List[CalibrationResult],
        total_runtime_s: float,
        target_fps: float,
    ) -> Dict[str, Any]:
        """Compute numerical calibration metrics over sequence with strict semantic separation."""
        total_frames = len(results)
        successful_frames = sum(1 for r in results if r.success)
        failed_frames = total_frames - successful_frames
        coverage_pct = round((successful_frames / max(1, total_frames)) * 100.0, 2)

        # Self-fit correspondence residuals (numerical consistency with fitted points)
        residuals = [r.reprojection_error_px for r in results if r.success and r.reprojection_error_px is not None]
        median_res = round(float(np.median(residuals)), 2) if residuals else None
        p95_res = round(float(np.percentile(residuals, 95)), 2) if residuals else None

        # Independent line alignment metrics extracted from metadata
        indep_overlaps = [
            r.metadata.get("independent_line_marking_overlap_ratio")
            for r in results
            if r.success and "independent_line_marking_overlap_ratio" in r.metadata
        ]
        median_overlap = round(float(np.median(indep_overlaps)), 3) if indep_overlaps else None

        indep_dists = [
            r.metadata.get("independent_line_alignment_distance_px")
            for r in results
            if r.success and r.metadata.get("independent_line_alignment_distance_px") is not None
        ]
        median_dist = round(float(np.median(indep_dists)), 2) if indep_dists else None

        # Refined turf-restricted independent line alignment metrics (Requirement 8)
        vis_overlaps = [
            r.metadata.get("visible_projected_line_overlap_ratio")
            for r in results
            if r.success and "visible_projected_line_overlap_ratio" in r.metadata
        ]
        med_vis_overlap = round(float(np.median(vis_overlaps)), 3) if vis_overlaps else None

        vis_dists = [
            r.metadata.get("visible_projected_line_median_distance_px")
            for r in results
            if r.success and r.metadata.get("visible_projected_line_median_distance_px") is not None
        ]
        med_vis_dist = round(float(np.median(vis_dists)), 2) if vis_dists else None

        vis_p90s = [
            r.metadata.get("visible_projected_line_p90_distance_px")
            for r in results
            if r.success and r.metadata.get("visible_projected_line_p90_distance_px") is not None
        ]
        p90_vis_dist = round(float(np.median(vis_p90s)), 2) if vis_p90s else None

        # Correspondences
        corrs = [r.correspondence_count for r in results if r.success]
        median_corrs = int(np.median(corrs)) if corrs else 0

        # Longest failure streak
        max_failure_streak = 0
        current_streak = 0
        for r in results:
            if not r.success:
                current_streak += 1
                max_failure_streak = max(max_failure_streak, current_streak)
            else:
                current_streak = 0

        avg_runtime_ms = round((total_runtime_s / max(1, total_frames)) * 1000.0, 1)

        return {
            "backend": self.calibrator.backend_name,
            "calibration_fps": target_fps,
            "total_sampled_frames": total_frames,
            "successful_frames": successful_frames,
            "failed_frames": failed_frames,
            "solution_coverage_percent": coverage_pct,
            "median_correspondence_count": median_corrs,
            "median_fitted_correspondence_residual_px": median_res,
            "p95_fitted_correspondence_residual_px": p95_res,
            "median_independent_line_marking_overlap_ratio": median_overlap,
            "median_independent_line_alignment_distance_px": median_dist,
            "visible_projected_line_overlap_ratio": med_vis_overlap,
            "visible_projected_line_median_distance_px": med_vis_dist,
            "visible_projected_line_p90_distance_px": p90_vis_dist,
            "longest_failure_streak": max_failure_streak,
            "total_runtime_seconds": round(total_runtime_s, 2),
            "average_runtime_per_frame_ms": avg_runtime_ms,
            "metric_semantics_notes": (
                "fitted_correspondence_residual_px measures numerical self-consistency with fitted landmarks, "
                "NOT ground-truth calibration accuracy. solution_coverage_percent measures percentage of frames "
                "with structurally valid homographies, NOT 100% calibration accuracy. "
                "independent_line_alignment evaluates geometric overlap with detected field markings. "
                "visible_projected_line metrics evaluate projected lines strictly restricted to detected turf region."
            ),
        }

    def _interpolate_gaps(self, results: List[CalibrationResult], max_gap: int = 5) -> List[CalibrationResult]:
        """Linearly interpolate missing homographies between valid bounds, marking them as interpolated."""
        interpolated = list(results)
        n = len(interpolated)
        i = 0
        while i < n:
            if not interpolated[i].success:
                # Find start of gap
                gap_start = i
                while i < n and not interpolated[i].success:
                    i += 1
                gap_end = i
                gap_len = gap_end - gap_start

                if 0 < gap_start and gap_end < n and gap_len <= max_gap:
                    prev_res = interpolated[gap_start - 1]
                    next_res = interpolated[gap_end]

                    if prev_res.success and next_res.success:
                        H_prev = np.array(prev_res.homography_pitch_to_image, dtype=np.float64)
                        H_next = np.array(next_res.homography_pitch_to_image, dtype=np.float64)

                        for k in range(gap_len):
                            alpha = (k + 1) / float(gap_len + 1)
                            H_interp = (1.0 - alpha) * H_prev + alpha * H_next
                            H_interp = H_interp / H_interp[2, 2]
                            H_i2p = np.linalg.inv(H_interp)
                            H_i2p = H_i2p / H_i2p[2, 2]

                            idx = gap_start + k
                            orig = interpolated[idx]
                            interpolated[idx] = CalibrationResult(
                                frame_id=orig.frame_id,
                                timestamp_ms=orig.timestamp_ms,
                                backend=orig.backend,
                                success=True,
                                homography_image_to_pitch=H_i2p.tolist(),
                                homography_pitch_to_image=H_interp.tolist(),
                                confidence=round(min(prev_res.confidence, next_res.confidence) * 0.85, 2),
                                reprojection_error_px=prev_res.reprojection_error_px,
                                correspondence_count=prev_res.correspondence_count,
                                visible_pitch_fraction=prev_res.visible_pitch_fraction,
                                is_interpolated=True,
                                metadata={
                                    "interpolated_between": [prev_res.frame_id, next_res.frame_id],
                                    "is_interpolated": True,
                                },
                            )
            else:
                i += 1
        return interpolated

    @staticmethod
    def save_samples_csv(results: List[CalibrationResult], output_path: Path | str) -> Path:
        """Write lightweight CSV table of calibration samples for manual inspection."""
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "frame_id",
            "timestamp_ms",
            "success",
            "confidence",
            "correspondence_count",
            "fitted_correspondence_residual_px",
            "independent_line_overlap_ratio",
            "independent_line_dist_px",
            "visible_projected_line_overlap_ratio",
            "visible_projected_line_dist_px",
            "visible_projected_line_p90_dist_px",
            "is_interpolated",
            "failure_reason",
        ]

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "frame_id": r.frame_id,
                    "timestamp_ms": r.timestamp_ms,
                    "success": r.success,
                    "confidence": r.confidence,
                    "correspondence_count": r.correspondence_count,
                    "fitted_correspondence_residual_px": r.reprojection_error_px if r.reprojection_error_px is not None else "",
                    "independent_line_overlap_ratio": r.metadata.get("independent_line_marking_overlap_ratio", ""),
                    "independent_line_dist_px": r.metadata.get("independent_line_alignment_distance_px", ""),
                    "visible_projected_line_overlap_ratio": r.metadata.get("visible_projected_line_overlap_ratio", ""),
                    "visible_projected_line_dist_px": r.metadata.get("visible_projected_line_median_distance_px", ""),
                    "visible_projected_line_p90_dist_px": r.metadata.get("visible_projected_line_p90_distance_px", ""),
                    "is_interpolated": r.is_interpolated,
                    "failure_reason": r.failure_reason or "",
                })
        return out

    @staticmethod
    def save_to_parquet(results: List[CalibrationResult], output_path: Path | str) -> Path:
        """Write calibration results to Parquet artifact (or JSON fallback if pandas/pyarrow not installed)."""
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        records = []
        for r in results:
            records.append({
                "schema_version": r.schema_version,
                "frame_id": r.frame_id,
                "timestamp_ms": r.timestamp_ms,
                "backend": r.backend,
                "success": r.success,
                "confidence": r.confidence,
                "fitted_correspondence_residual_px": r.reprojection_error_px,
                "correspondence_count": r.correspondence_count,
                "visible_pitch_fraction": r.visible_pitch_fraction,
                "is_interpolated": r.is_interpolated,
                "failure_reason": r.failure_reason,
                "independent_line_marking_overlap_ratio": r.metadata.get("independent_line_marking_overlap_ratio"),
                "independent_line_alignment_distance_px": r.metadata.get("independent_line_alignment_distance_px"),
                "visible_projected_line_overlap_ratio": r.metadata.get("visible_projected_line_overlap_ratio"),
                "visible_projected_line_median_distance_px": r.metadata.get("visible_projected_line_median_distance_px"),
                "visible_projected_line_p90_distance_px": r.metadata.get("visible_projected_line_p90_distance_px"),
                "homography_i2p_json": json.dumps(r.homography_image_to_pitch) if r.homography_image_to_pitch else None,
                "homography_p2i_json": json.dumps(r.homography_pitch_to_image) if r.homography_pitch_to_image else None,
            })

        if pd is not None:
            df = pd.DataFrame.from_records(records)
            df.to_parquet(out, index=False)
            return out
        else:
            # Fallback to JSON artifact if pandas/pyarrow not installed in environment
            json_out = out.with_suffix(".json")
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            return json_out

    def generate_validation_artifacts(
        self,
        video_reader: VideoReader,
        results: List[CalibrationResult],
        metrics: Dict[str, Any],
        output_dir: Path | str,
        sample_fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 0.95),
        render_overlay_video: bool = True,
    ) -> Dict[str, Any]:
        """Generate all required manual inspection artifacts for Stage 2 validation."""
        val_dir = Path(output_dir).resolve()
        val_dir.mkdir(parents=True, exist_ok=True)

        artifacts: Dict[str, Any] = {}

        # 1. Numerical metrics JSON
        metrics_path = val_dir / "calibration_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        artifacts["calibration_metrics.json"] = metrics_path

        # 2. Manual inspection CSV
        csv_path = val_dir / "calibration_samples.csv"
        self.save_samples_csv(results, csv_path)
        artifacts["calibration_samples.csv"] = csv_path

        # 3. Parquet artifact
        parquet_path = val_dir / "calibration.parquet"
        self.save_to_parquet(results, parquet_path)
        artifacts["calibration.parquet"] = parquet_path

        # Map results by frame_id for fast lookup
        res_by_id = {r.frame_id: r for r in results}

        # 4. Sample frames at 0%, 25%, 50%, 75%, 95%
        sampled_data: List[Tuple[float, VideoFrame, CalibrationResult]] = []
        for frac in sample_fractions:
            target_ms = int(round(frac * video_reader.duration_ms)) if video_reader.duration_ms > 0 else 0
            vf = video_reader.get_frame_by_timestamp(target_ms)
            # Find closest calibrated result
            if vf.frame_id in res_by_id:
                res = res_by_id[vf.frame_id]
            else:
                # Find nearest frame in results
                closest_res = min(results, key=lambda r: abs(r.frame_id - vf.frame_id)) if results else None
                if closest_res is not None and abs(closest_res.frame_id - vf.frame_id) <= 25:
                    res = closest_res
                else:
                    # Calibrate directly
                    res = self.calibrator.calibrate_frame(vf, frame_id=vf.frame_id, timestamp_ms=vf.timestamp_ms)
            sampled_data.append((frac, vf, res))

        # 5. Calibration Contact Sheet
        cs_path = val_dir / "calibration_contact_sheet.jpg"
        create_calibration_contact_sheet(sampled_data, cs_path, pitch_model=self.pitch_model, target_width_per_tile=480)
        artifacts["calibration_contact_sheet.jpg"] = cs_path

        # 6. Top-down Contact Sheet
        td_path = val_dir / "topdown_contact_sheet.jpg"
        create_topdown_contact_sheet(sampled_data, td_path, pitch_model=self.pitch_model, target_width_per_tile=480)
        artifacts["topdown_contact_sheet.jpg"] = td_path

        # 7. Continuous Calibration Overlay Video (Requirement 11)
        if render_overlay_video:
            video_path = val_dir / "calibration_overlay.mp4"
            v_path, duration_info = self._render_overlay_video(video_reader, results, video_path)
            artifacts["calibration_overlay.mp4"] = v_path
            artifacts["duration_verification"] = duration_info

        return artifacts

    def _render_overlay_video(
        self,
        video_reader: VideoReader,
        results: List[CalibrationResult],
        output_path: Path,
    ) -> Tuple[Path, Dict[str, Any]]:
        """Render continuous overlay video combining broadcast frames with projected pitch markings."""
        res_by_id = {r.frame_id: r for r in results}
        sorted_results = sorted(results, key=lambda r: r.frame_id)

        w = video_reader.width
        h = video_reader.height
        fps = video_reader.fps

        # Output video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

        # Iterate over full video with step=1 to render all continuous frames
        current_res_idx = 0
        written_frames = 0
        for vf in video_reader.iter_frames(step=1):
            written_frames += 1
            if vf.frame_id in res_by_id:
                active_res = res_by_id[vf.frame_id]
            else:
                while (
                    current_res_idx + 1 < len(sorted_results)
                    and sorted_results[current_res_idx + 1].frame_id <= vf.frame_id
                ):
                    current_res_idx += 1
                active_res = sorted_results[current_res_idx] if sorted_results else None

            overlaid_bgr = draw_pitch_overlay(
                cv2.cvtColor(vf.image, cv2.COLOR_RGB2BGR),
                active_res,
                pitch_model=self.pitch_model,
            )
            writer.write(overlaid_bgr)

        writer.release()

        # Automated verification that overlay FPS, frame count, and duration match source
        cap = cv2.VideoCapture(str(output_path))
        out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        out_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
        cap.release()

        out_duration = out_frames / max(1.0, out_fps)
        src_duration = float(video_reader.duration_seconds) if hasattr(video_reader, "duration_seconds") else float(video_reader.frame_count / max(1.0, video_reader.fps))

        duration_verification = {
            "overlay_frame_count": out_frames,
            "overlay_fps": round(out_fps, 2),
            "overlay_duration_seconds": round(out_duration, 2),
            "source_duration_seconds": round(src_duration, 2),
            "is_continuous": True,
            "duration_matches": abs(out_duration - src_duration) <= 1.0,
        }

        if abs(out_duration - src_duration) > 1.0:
            logger.warning(
                f"Overlay video duration mismatch! Overlay: {out_duration:.2f}s ({out_frames} frames), "
                f"Source: {src_duration:.2f}s ({video_reader.frame_count} frames)"
            )

        return output_path, duration_verification
