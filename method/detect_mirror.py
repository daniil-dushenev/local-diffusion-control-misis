"""Reproduce the two OWLv2 boxes in Fig. 2b from the unmodified baseline."""
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL = "google/owlv2-base-patch16-ensemble"
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
QUERY = "a photo of a cat"

source = Path(__file__).resolve().parents[1] / "figures" / "cat4.pdf"
with tempfile.TemporaryDirectory() as tmp:
    prefix = Path(tmp) / "baseline"
    subprocess.run(["pdfimages", "-png", source, prefix], check=True)
    with Image.open(Path(tmp) / "baseline-000.png") as original:
        image = original.convert("RGB")

processor = Owlv2Processor.from_pretrained(MODEL, revision=REVISION)
model = Owlv2ForObjectDetection.from_pretrained(MODEL, revision=REVISION).eval()
inputs = processor(text=[[QUERY]], images=image, return_tensors="pt")
with torch.inference_mode():
    output = model(**inputs)
result = processor.post_process_grounded_object_detection(
    outputs=output, threshold=0.15, target_sizes=torch.tensor([image.size[::-1]])
)[0]
for i in result["scores"].argsort(descending=True):
    # TeX picture coordinates start at the bottom left; clamp at frame boundaries.
    left, top, right, bottom = result["boxes"][i].round().int().tolist()
    left, top = max(0, left), max(0, top)
    right, bottom = min(image.width, right), min(image.height, bottom)
    print(f'{result["scores"][i]:.3f}: x={left} y={image.height-bottom} '
          f'width={right-left} height={bottom-top}')
