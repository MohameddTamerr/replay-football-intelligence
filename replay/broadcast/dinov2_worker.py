"""Standalone worker script for DINOv2 visual embedding extraction.

Runs in an isolated external Python environment containing PyTorch.
Reads JSON request from standard input:
{
    "video_path": "path/to/video.mp4",
    "frame_indices": [10, 20, 30],
    "model_id": "facebook/dinov2-small"
}
Writes JSON response to standard output:
{
    "status": "OK",
    "embeddings": [[...], [...]]
}

License / Model Provenance:
- DINOv2: Apache 2.0 License by Meta AI Research.
- Architecture: ViT-S/14, 384 embedding dimensions.
"""

import json
import sys
import cv2
import numpy as np


def main():
    try:
        raw_input = sys.stdin.read()
        req = json.loads(raw_input)
        video_path = req["video_path"]
        frame_indices = req["frame_indices"]
        model_id = req.get("model_id", "facebook/dinov2-small")

        import torch
        import torchvision.transforms as T
        from PIL import Image

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load standard lightweight DINOv2 model
        # Try transformers first, then torch.hub fallback
        try:
            from transformers import AutoImageProcessor, AutoModel
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id).to(device)
            model.eval()

            cap = cv2.VideoCapture(video_path)
            embeddings = []

            for fid in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
                ret, frame = cap.read()
                if not ret or frame is None:
                    embeddings.append([0.0] * 384)
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                inputs = processor(images=pil_img, return_tensors="pt").to(device)

                with torch.no_grad():
                    outputs = model(**inputs)
                    # CLS token embedding (first token)
                    cls_emb = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()
                    norm = np.linalg.norm(cls_emb)
                    if norm > 0:
                        cls_emb /= norm
                    embeddings.append(cls_emb.tolist())

            cap.release()
            resp = {"status": "OK", "embeddings": embeddings, "device": device}
            print(json.dumps(resp))
            return
        except Exception:
            # Fallback to torch.hub dinov2_vits14
            hub_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
            hub_model.eval()

            transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

            cap = cv2.VideoCapture(video_path)
            embeddings = []

            for fid in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
                ret, frame = cap.read()
                if not ret or frame is None:
                    embeddings.append([0.0] * 384)
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                tensor = transform(pil_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    cls_emb = hub_model(tensor).squeeze(0).cpu().numpy()
                    norm = np.linalg.norm(cls_emb)
                    if norm > 0:
                        cls_emb /= norm
                    embeddings.append(cls_emb.tolist())

            cap.release()
            resp = {"status": "OK", "embeddings": embeddings, "device": device}
            print(json.dumps(resp))
            return

    except Exception as e:
        resp = {"status": "ERROR", "error": str(e)}
        print(json.dumps(resp))
        sys.exit(1)


if __name__ == "__main__":
    main()
