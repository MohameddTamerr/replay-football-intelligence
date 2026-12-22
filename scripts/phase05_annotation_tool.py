"""Windows-friendly Tk UI for independent RE:PLAY pitch-landmark annotation."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replay.evaluation.annotation_quality import validate_annotation_frame
from replay.annotation.ai_assistance import SuggestionReviewStore


class AnnotationApp:
    def __init__(self, root: tk.Tk, manifest_path: Path, annotations_path: Path, source_id: str | None,
                 suggestions_path: Path | None = None, review_path: Path | None = None):
        self.root, self.manifest_path, self.annotations_path = root, manifest_path, annotations_path
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
        self.sources = self.manifest["sources"]
        if source_id:
            self.sources = [source for source in self.sources if source["source_id"] == source_id]
        if not self.sources:
            raise ValueError("No matching benchmark source")
        self.source_index = self.frame_index = 0
        self.zoom = 1.0
        self.center = self.image = None
        self.display_origin = (0, 0)
        self.display_scale = 1.0
        self.photo = None
        self.review_store = SuggestionReviewStore(suggestions_path, review_path) if suggestions_path and review_path else None
        self.correcting_suggestion = None
        self.landmarks = {item["landmark_id"]: item for item in self.manifest["landmark_catalog"]}
        self._build(); self._load_frame()

    @property
    def source(self): return self.sources[self.source_index]

    @property
    def candidate(self): return self.source["candidate_frames"][self.frame_index]

    def _video_annotations(self):
        return next(video for video in self.annotations["videos"] if video["source_id"] == self.source["source_id"])

    def _frame_annotations(self, create: bool = True):
        frames = self._video_annotations()["frames"]
        found = next((frame for frame in frames if frame["frame_id"] == self.candidate["frame_id"]), None)
        if found is None and create:
            found = {"frame_id": self.candidate["frame_id"], "shot_id": self.candidate.get("shot_id"),
                     "camera_type": self.source["camera_type"], "camera_cut_before": self.candidate.get("camera_cut_before"),
                     "review_tags": list(self.candidate.get("review_tags", [])), "insufficiently_observable": False,
                     "insufficient_reason": "", "landmarks": [],
                     "review": {"status": "draft", "annotator": "", "notes": ""}}
            frames.append(found); frames.sort(key=lambda frame: frame["frame_id"])
        return found

    def _build(self):
        self.root.title("RE:PLAY Independent Pitch-Landmark Annotation"); self.root.geometry("1600x900")
        toolbar = ttk.Frame(self.root); toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Previous", command=lambda: self._move(-1)).pack(side="left")
        ttk.Button(toolbar, text="Next", command=lambda: self._move(1)).pack(side="left")
        ttk.Label(toolbar, text="Queue index/frame:").pack(side="left", padx=(12, 2))
        self.goto_var = tk.StringVar(); goto = ttk.Entry(toolbar, textvariable=self.goto_var, width=9); goto.pack(side="left")
        goto.bind("<Return>", lambda _event: self._goto()); ttk.Button(toolbar, text="Go", command=self._goto).pack(side="left", padx=(2, 8))
        self.title_var = tk.StringVar(); ttk.Label(toolbar, textvariable=self.title_var).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Save", command=self._save).pack(side="right")
        controls = ttk.Frame(self.root); controls.pack(fill="x")
        ttk.Label(controls, text="Semantic landmark:").pack(side="left")
        self.landmark_var = tk.StringVar(value=next(iter(self.landmarks)))
        ttk.Combobox(controls, textvariable=self.landmark_var, values=list(self.landmarks), width=35, state="readonly").pack(side="left", padx=4)
        ttk.Label(controls, text="Confidence:").pack(side="left"); self.conf_var = tk.StringVar(value="high")
        ttk.Combobox(controls, textvariable=self.conf_var, values=["high", "medium", "low"], width=9, state="readonly").pack(side="left", padx=4)
        ttk.Label(controls, text="Visibility:").pack(side="left"); self.visibility_var = tk.StringVar(value="visible")
        ttk.Combobox(controls, textvariable=self.visibility_var, values=["visible", "partially_occluded", "uncertain"], width=20, state="readonly").pack(side="left", padx=4)
        self.show_predictions_var = tk.BooleanVar(value=bool(self.review_store))
        ttk.Checkbutton(controls, text="Show AI suggestions", variable=self.show_predictions_var, command=self._render,
                        state="normal" if self.review_store else "disabled").pack(side="left", padx=(12, 2))
        ttk.Label(controls, text="Min raw score:").pack(side="left")
        self.prediction_threshold_var = tk.StringVar(value="0.50")
        threshold_box = ttk.Combobox(controls, textvariable=self.prediction_threshold_var,
                                     values=["0.25", "0.40", "0.50", "0.60", "0.75"], width=6, state="readonly")
        threshold_box.pack(side="left", padx=3); threshold_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_suggestions())
        self.metadata_var = tk.StringVar(); ttk.Label(self.root, textvariable=self.metadata_var, wraplength=1500).pack(fill="x", padx=4, pady=3)
        body = ttk.Frame(self.root); body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, width=1280, height=720, bg="black"); self.canvas.pack(side="left", fill="both", expand=True)
        side = ttk.Frame(body, width=330); side.pack(side="right", fill="y")
        ttk.Label(side, text="Annotations (select to edit)").pack(anchor="w")
        self.listbox = tk.Listbox(side, width=52, height=22); self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._select_annotation)
        ttk.Button(side, text="Delete selected", command=self._delete).pack(fill="x")
        ttk.Separator(side).pack(fill="x", pady=6)
        ttk.Label(side, text="AI suggestions (raw scores, not probabilities)").pack(anchor="w")
        self.suggestion_listbox = tk.Listbox(side, width=52, height=8, selectmode="extended")
        self.suggestion_listbox.pack(fill="x")
        self.suggestion_listbox.bind("<<ListboxSelect>>", self._select_suggestion)
        ai_buttons = ttk.Frame(side); ai_buttons.pack(fill="x")
        state = "normal" if self.review_store else "disabled"
        ttk.Button(ai_buttons, text="Accept", command=self._accept_suggestions, state=state).pack(side="left", expand=True, fill="x")
        ttk.Button(ai_buttons, text="Correct", command=self._begin_correction, state=state).pack(side="left", expand=True, fill="x")
        ttk.Button(ai_buttons, text="Reject", command=self._reject_suggestions, state=state).pack(side="left", expand=True, fill="x")
        self.inspected_var = tk.BooleanVar()
        ttk.Checkbutton(side, text="I inspected selected suggestion(s)", variable=self.inspected_var,
                        state=state).pack(anchor="w")
        self.progress_var = tk.StringVar(value="AI assistance disabled" if not self.review_store else "")
        ttk.Label(side, textvariable=self.progress_var, wraplength=315).pack(anchor="w", fill="x")
        ttk.Label(side, text="Cut before frame").pack(anchor="w", pady=(10, 0)); self.cut_var = tk.StringVar(value="unknown")
        ttk.Combobox(side, textvariable=self.cut_var, values=["unknown", "yes", "no"], state="readonly").pack(fill="x")
        ttk.Label(side, text="Review tags (comma-separated)").pack(anchor="w", pady=(10, 0)); self.tags_var = tk.StringVar()
        ttk.Entry(side, textvariable=self.tags_var).pack(fill="x")
        self.insufficient_var = tk.BooleanVar()
        ttk.Checkbutton(side, text="Insufficiently observable", variable=self.insufficient_var, command=self._quality_feedback).pack(anchor="w", pady=(10, 0))
        ttk.Label(side, text="Insufficient-observability reason").pack(anchor="w"); self.insufficient_reason_var = tk.StringVar()
        ttk.Entry(side, textvariable=self.insufficient_reason_var).pack(fill="x")
        ttk.Label(side, text="Annotator").pack(anchor="w", pady=(10, 0)); self.annotator_var = tk.StringVar()
        ttk.Entry(side, textvariable=self.annotator_var).pack(fill="x")
        ttk.Label(side, text="Notes").pack(anchor="w", pady=(10, 0)); self.notes = tk.Text(side, height=4, width=40); self.notes.pack(fill="x")
        self.validated_var = tk.BooleanVar(); ttk.Checkbutton(side, text="Frame reviewed and validated", variable=self.validated_var).pack(anchor="w", pady=8)
        ttk.Label(side, text="Quality control").pack(anchor="w"); self.qc_var = tk.StringVar(value="Not checked")
        ttk.Label(side, textvariable=self.qc_var, wraplength=315).pack(anchor="w", fill="x")
        ttk.Label(side, text="Wheel: zoom • Left click: place/update\nSelect a row, then click to correct it.\nPredicted calibration is never displayed.").pack(anchor="w", pady=(10, 0))
        self.canvas.bind("<Button-1>", self._click); self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Configure>", lambda _event: self._render() if self.image is not None else None)
        self.root.bind("<Left>", lambda _event: self._move(-1)); self.root.bind("<Right>", lambda _event: self._move(1))
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _load_frame(self):
        cap = cv2.VideoCapture(self.source["video_path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, self.candidate["frame_id"])
        ok, self.image = cap.read(); cap.release()
        if not ok: raise ValueError(f"Cannot read frame {self.candidate['frame_id']}")
        self.center = (self.image.shape[1] / 2, self.image.shape[0] / 2); self.zoom = 1.0
        existing = self._frame_annotations(False); cut = None if not existing else existing.get("camera_cut_before")
        self.cut_var.set("unknown" if cut is None else ("yes" if cut else "no"))
        self.tags_var.set(",".join(existing.get("review_tags", [])) if existing else "")
        self.insufficient_var.set(bool(existing and existing.get("insufficiently_observable")))
        self.insufficient_reason_var.set(existing.get("insufficient_reason", "") if existing else "")
        self.annotator_var.set(existing.get("review", {}).get("annotator", "") if existing else "")
        self.notes.delete("1.0", "end"); self.notes.insert("1.0", existing.get("review", {}).get("notes", "") if existing else "")
        self.validated_var.set(bool(existing and existing.get("review", {}).get("status") == "validated"))
        self.goto_var.set(str(self.frame_index + 1)); reasons = ", ".join(self.candidate.get("selection_reasons", []))
        self.title_var.set(f"{self.frame_index + 1}/{len(self.source['candidate_frames'])} • frame {self.candidate['frame_id']} • {reasons}")
        pitch = self.source.get("pitch_dimensions", {}); timestamp = self.candidate["frame_id"] / float(self.source.get("fps") or 1.0)
        self.metadata_var.set(f"source={self.source['source_id']} | frame={self.candidate['frame_id']} | t={timestamp:.3f}s | "
                              f"shot={self.candidate.get('shot_id', 'unknown')} | {self.source['width']}×{self.source['height']} @ {self.source['fps']:.3f} fps | "
                              f"pitch={pitch.get('length_m')}×{pitch.get('width_m')} m ({pitch.get('status')}; {pitch.get('provenance')})")
        self.correcting_suggestion = None
        self._render(); self._refresh_list(); self._refresh_suggestions(); self._quality_feedback()

    def _render(self):
        if self.image is None: return
        height, width = self.image.shape[:2]; crop_width = max(64, int(width / self.zoom)); crop_height = max(64, int(height / self.zoom)); cx, cy = self.center
        x0 = max(0, min(width - crop_width, int(cx - crop_width / 2))); y0 = max(0, min(height - crop_height, int(cy - crop_height / 2)))
        crop = self.image[y0:y0 + crop_height, x0:x0 + crop_width].copy(); self.display_origin = (x0, y0)
        canvas_width = max(640, self.canvas.winfo_width()); canvas_height = max(360, self.canvas.winfo_height()); scale = min(canvas_width / crop_width, canvas_height / crop_height)
        shown = cv2.resize(crop, (int(crop_width * scale), int(crop_height * scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR); self.display_scale = scale
        for landmark in (self._frame_annotations(False) or {}).get("landmarks", []):
            px = int((landmark["image_x"] - x0) * scale); py = int((landmark["image_y"] - y0) * scale)
            if 0 <= px < shown.shape[1] and 0 <= py < shown.shape[0]:
                color = (0, 220, 255) if landmark.get("visibility") != "visible" else (0, 255, 0)
                cv2.circle(shown, (px, py), 6, color, -1); cv2.putText(shown, landmark["landmark_id"], (px + 8, py - 5), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
        if self.review_store and self.show_predictions_var.get():
            for suggestion in self._pending_suggestions():
                px = int((suggestion["image_x"] - x0) * scale); py = int((suggestion["image_y"] - y0) * scale)
                if 0 <= px < shown.shape[1] and 0 <= py < shown.shape[0]:
                    cv2.drawMarker(shown, (px, py), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
                    cv2.putText(shown, f"AI {suggestion['landmark_id']} {suggestion['confidence']:.2f}",
                                (px + 8, py + 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 0, 255), 1)
        ok, encoded = cv2.imencode(".png", shown)
        if not ok: return
        self.photo = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()).decode("ascii")); self.canvas.delete("all"); self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

    def _click(self, event):
        x0, y0 = self.display_origin; x = x0 + event.x / self.display_scale; y = y0 + event.y / self.display_scale
        height, width = self.image.shape[:2]
        if not (0 <= x < width and 0 <= y < height): return
        if self.correcting_suggestion is not None:
            suggestion = self.correcting_suggestion
            try:
                decision = self.review_store.record(self.source["source_id"], self.candidate["frame_id"], suggestion,
                                                    "corrected", self.annotator_var.get(), self.inspected_var.get(), (x, y))
            except ValueError as exc:
                messagebox.showwarning("Review required", str(exc)); return
            item = self.review_store.final_annotation(decision, self.manifest, self.source, self.conf_var.get(),
                                                      self.visibility_var.get(), self._frame_annotations().get("shot_id"))
            self._upsert_landmark(item); self.correcting_suggestion = None; self.inspected_var.set(False)
            self._render(); self._refresh_list(); self._refresh_suggestions(); self._quality_feedback(); return
        frame = self._frame_annotations(); landmark_id = self.landmark_var.get(); spec = self.landmarks[landmark_id]; pitch = self.source.get("pitch_dimensions", {})
        item = {"source_id": self.source["source_id"], "frame_id": self.candidate["frame_id"], "shot_id": frame.get("shot_id"),
                "landmark_id": landmark_id, "image_x": round(x, 2), "image_y": round(y, 2), "pitch_x": spec["pitch_x"], "pitch_y": spec["pitch_y"],
                "coordinate_convention": self.manifest.get("coordinate_convention", "replay.pitch.center.xy-m.v1"), "pitch_dimension_source": pitch.get("provenance"),
                "annotation_confidence": self.conf_var.get(), "visibility": self.visibility_var.get(),
                "provenance": {"method": "manual_click", "annotator": self.annotator_var.get().strip() or None, "tool": "phase05_annotation_tool", "prediction_visible": False}}
        old = next((index for index, value in enumerate(frame["landmarks"]) if value["landmark_id"] == landmark_id), None)
        if old is None: frame["landmarks"].append(item)
        else: frame["landmarks"][old] = item
        self._render(); self._refresh_list(); self._quality_feedback()

    def _upsert_landmark(self, item):
        if item is None: return
        frame = self._frame_annotations()
        old = next((index for index, value in enumerate(frame["landmarks"]) if value["landmark_id"] == item["landmark_id"]), None)
        if old is None: frame["landmarks"].append(item)
        else: frame["landmarks"][old] = item

    def _wheel(self, event):
        self.center = (self.display_origin[0] + event.x / self.display_scale, self.display_origin[1] + event.y / self.display_scale)
        self.zoom = max(1.0, min(8.0, self.zoom * (1.25 if event.delta > 0 else .8))); self._render()

    def _refresh_list(self):
        self.listbox.delete(0, "end")
        for landmark in (self._frame_annotations(False) or {}).get("landmarks", []):
            self.listbox.insert("end", f"{landmark['landmark_id']} @ ({landmark['image_x']:.1f}, {landmark['image_y']:.1f}) [{landmark.get('annotation_confidence', '?')}; {landmark.get('visibility', '?')}]")

    def _pending_suggestions(self):
        if not self.review_store: return []
        return self.review_store.pending_for_frame(self.source["source_id"], self.candidate["frame_id"],
                                                   float(self.prediction_threshold_var.get()))

    def _refresh_suggestions(self):
        self.suggestion_listbox.delete(0, "end")
        for item in self._pending_suggestions():
            self.suggestion_listbox.insert("end", f"{item['landmark_id']} @ ({item['image_x']:.1f}, {item['image_y']:.1f}) raw={item['confidence']:.3f}")
        if self.review_store:
            progress = self.review_store.progress(self.annotations)
            self.progress_var.set(" | ".join(f"{key.replace('_', ' ')}: {value}" for key, value in progress.items()))
        self._render()

    def _selected_suggestions(self):
        pending = self._pending_suggestions()
        return [pending[index] for index in self.suggestion_listbox.curselection() if index < len(pending)]

    def _select_suggestion(self, _event=None):
        selected = self._selected_suggestions()
        if selected:
            item = selected[0]; self.landmark_var.set(item["landmark_id"]); self.center = (item["image_x"], item["image_y"])

    def _review_ready(self):
        if not self.annotator_var.get().strip() or not self.inspected_var.get():
            messagebox.showwarning("Review required", "Enter the annotator name and confirm that the selected suggestion(s) were inspected.")
            return False
        return True

    def _accept_suggestions(self):
        selected = self._selected_suggestions()
        if not selected or not self._review_ready(): return
        for suggestion in selected:
            decision = self.review_store.record(self.source["source_id"], self.candidate["frame_id"], suggestion,
                                                "accepted", self.annotator_var.get(), True)
            item = self.review_store.final_annotation(decision, self.manifest, self.source, self.conf_var.get(),
                                                      self.visibility_var.get(), self._frame_annotations().get("shot_id"))
            self._upsert_landmark(item)
        self.inspected_var.set(False); self._refresh_list(); self._refresh_suggestions(); self._quality_feedback()

    def _begin_correction(self):
        selected = self._selected_suggestions()
        if len(selected) != 1 or not self._review_ready():
            if len(selected) != 1: messagebox.showwarning("Select one", "Select exactly one suggestion to correct.")
            return
        self.correcting_suggestion = selected[0]
        self.qc_var.set("Correction mode: click the inspected landmark's correct image location.")

    def _reject_suggestions(self):
        selected = self._selected_suggestions()
        if not selected or not self._review_ready(): return
        for suggestion in selected:
            self.review_store.record(self.source["source_id"], self.candidate["frame_id"], suggestion,
                                     "rejected", self.annotator_var.get(), True)
        self.inspected_var.set(False); self._refresh_suggestions()

    def _select_annotation(self, _event=None):
        selection = self.listbox.curselection()
        if not selection: return
        item = self._frame_annotations()["landmarks"][selection[0]]; self.landmark_var.set(item["landmark_id"])
        self.conf_var.set(item.get("annotation_confidence", "high")); self.visibility_var.set(item.get("visibility", "visible")); self.center = (float(item["image_x"]), float(item["image_y"]))

    def _delete(self):
        selection = self.listbox.curselection()
        if selection:
            del self._frame_annotations()["landmarks"][selection[0]]; self._render(); self._refresh_list(); self._quality_feedback()

    def _sync_fields(self):
        frame = self._frame_annotations(); cut = self.cut_var.get(); frame["camera_cut_before"] = None if cut == "unknown" else cut == "yes"
        frame["review_tags"] = [value.strip() for value in self.tags_var.get().split(",") if value.strip()]
        frame["insufficiently_observable"] = self.insufficient_var.get(); frame["insufficient_reason"] = self.insufficient_reason_var.get().strip()
        frame["review"] = {"status": "validated" if self.validated_var.get() else "draft", "annotator": self.annotator_var.get().strip(), "notes": self.notes.get("1.0", "end").strip()}
        for landmark in frame["landmarks"]: landmark.setdefault("provenance", {})["annotator"] = frame["review"]["annotator"] or None
        if self.review_store and frame["review"]["status"] == "validated":
            frame["review"]["assistance_mode"] = "ai_assisted"
        self.annotations["status"] = "in_progress"; return frame

    def _quality_feedback(self):
        frame = self._frame_annotations(False)
        if frame is None:
            self.qc_var.set("Draft has no annotations yet."); return {"errors": [], "warnings": []}
        frame["insufficiently_observable"] = self.insufficient_var.get(); result = validate_annotation_frame(frame, self.source)
        messages = [f"ERROR: {value}" for value in result["errors"]] + [f"WARN: {value}" for value in result["warnings"]]
        self.qc_var.set("QC passed." if not messages else "\n".join(messages[:8])); return result

    def _save(self, notify: bool = True):
        frame = self._sync_fields(); result = validate_annotation_frame(frame, self.source)
        if self.validated_var.get() and result["errors"]:
            frame["review"]["status"] = "draft"; self.validated_var.set(False); messagebox.showerror("Validation blocked", "Frame saved as draft. Fix:\n" + "\n".join(result["errors"]))
        temp = self.annotations_path.with_suffix(self.annotations_path.suffix + ".tmp"); temp.write_text(json.dumps(self.annotations, indent=2), encoding="utf-8"); temp.replace(self.annotations_path)
        self._quality_feedback(); self._refresh_suggestions()
        if notify: messagebox.showinfo("Saved", str(self.annotations_path))

    def _goto(self):
        value = self.goto_var.get().strip(); candidates = self.source["candidate_frames"]; target = None
        try:
            number = int(value)
            if 1 <= number <= len(candidates): target = number - 1
            else: target = next((index for index, item in enumerate(candidates) if item["frame_id"] == number), None)
        except ValueError: pass
        if target is None:
            messagebox.showwarning("Frame not in queue", "Enter a 1-based queue index or a selected frame ID."); return
        self._sync_fields(); self.frame_index = target; self._load_frame()

    def _move(self, delta):
        self._sync_fields(); self.frame_index = (self.frame_index + delta) % len(self.source["candidate_frames"]); self._load_frame()

    def _close(self): self._save(notify=False); self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--manifest", required=True); parser.add_argument("--annotations", required=True); parser.add_argument("--source-id")
    parser.add_argument("--suggestions"); parser.add_argument("--review-decisions")
    args = parser.parse_args()
    if bool(args.suggestions) != bool(args.review_decisions): parser.error("--suggestions and --review-decisions must be supplied together")
    root = tk.Tk(); AnnotationApp(root, Path(args.manifest), Path(args.annotations), args.source_id,
                                  Path(args.suggestions) if args.suggestions else None,
                                  Path(args.review_decisions) if args.review_decisions else None); root.mainloop(); return 0


if __name__ == "__main__": raise SystemExit(main())
