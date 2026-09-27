"""
One-off export script — run OFF-BOX, not on the Fedora inference box.

Exports ternaus/check_orientation's pretrained swsl_resnext50_32x4d
(https://github.com/ternaus/check_orientation, Apache-2.0) — a 4-class
rotation-detection model trained on OpenImages (0/90/180/270 degrees,
~91.28% published validation accuracy) — to ONNX, for onnxruntime's
CPUExecutionProvider (this box has no GPU, and check_orientation/timm/torch
are not runtime dependencies of orientation_service.py, only of this script).

Requires `torch`, `timm`, and `check_orientation` installed (none of which
are needed on the inference box):

    pip install torch timm check_orientation

Run with:

    python3 export_orientation_model.py [output_path]

The output defaults to models/orientation.onnx (relative to this script),
matching image_service.py's/scene_service.py's models/ layout. Copy the
result to the Fedora box's orientation-service models/ directory via
ansible/files/, the same way yolov8n.onnx and resnet18_places365.onnx are
already deployed (see ansible/backend.yml) — there's no pinned public
download for this exported form, only the original PyTorch checkpoint that
check_orientation itself fetches from its GitHub release.

Class-order convention (verified against check_orientation's own
check_orientation/dataloaders.py: each training example's label `k` is
produced via `np.rot90(upright_image, k)`, i.e. a CCW rotation): the
exported model's 4 output logits correspond, in index order, to
0 degrees, 90 degrees, 180 degrees, 270 degrees of COUNTER-CLOCKWISE
rotation already present in the input relative to upright. No index
remapping is needed — the model's own class order already matches this.

Raw logits are exported (activation=None), not softmax probabilities —
orientation_service.py applies softmax in Python, mirroring
scene_service.py's pattern (see its `softmax()` helper), so both ONNX
models follow the same convention.
"""

import sys
from pathlib import Path

import torch
from check_orientation.pre_trained_models import create_model

DEFAULT_OUTPUT = Path(__file__).parent / "models" / "orientation.onnx"
INPUT_SIZE = 224  # check_orientation's own config (configs/2020-11-16.yaml): plain 224x224 resize, no crop


def main():
    output_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = create_model("swsl_resnext50_32x4d", activation=None)
    model.eval()

    dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=12,
        input_names=["input"],
        output_names=["logits"],
        # Explicitly the legacy TorchScript-based exporter, not torch 2.5+'s
        # newer torch.export-based default: confirmed live that the new
        # exporter silently splits weights into a second `<name>.onnx.data`
        # sidecar file (this model's ~92MB of weights apparently crosses
        # whatever threshold triggers that), which is easy to deploy
        # incompletely (copy the .onnx, forget the .data) and breaks
        # onnxruntime.InferenceSession at load time with no obvious error
        # pointing at the missing file. The legacy exporter embeds
        # everything in one file, matching how image_service.py's YOLOv8n
        # and scene_service.py's Places365 model are already deployed.
        dynamo=False,
    )
    print(f"Exported to {output_path}")


if __name__ == "__main__":
    main()
