Local model artifacts that `backend.yml` deploys via `copy` (not `get_url`)
because no safe official pinned download URL exists for them. Not checked
into git — see `.gitignore`.

- `yolov8n.onnx` — required by the image-service task "Deploy YOLO ONNX
  model" in `backend.yml`. Ultralytics only publishes `.pt` weights, so
  export it yourself on any machine with `torch`/`ultralytics` installed:

      pip install ultralytics
      yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12

  then place the resulting `yolov8n.onnx` in this directory before running
  `ansible-playbook -i inventory.ini backend.yml`.

- `resnet18_places365.onnx` — required by the scene-service task "Deploy
  scene classification ONNX model" in `backend.yml`. CSAILVision only
  publishes a PyTorch checkpoint, so export it yourself (see
  `scene_service.py`'s docstring for full context):

      pip install torch torchvision onnx onnxscript
      curl -LO http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar
      python3 -c "
      import torch, torchvision.models as models
      import onnx
      from onnx.external_data_helper import convert_model_from_external_data

      model = models.resnet18(num_classes=365)
      ckpt = torch.load('resnet18_places365.pth.tar', map_location='cpu', weights_only=False)
      model.load_state_dict({k.replace('module.', ''): v for k, v in ckpt['state_dict'].items()})
      model.eval()
      torch.onnx.export(model, torch.randn(1, 3, 224, 224), 'resnet18_places365.onnx',
                         input_names=['input'], output_names=['output'], opset_version=12)

      # torch's exporter defaults to splitting weights into a sidecar
      # '.onnx.data' file for a model this size — merge them back into one
      # self-contained file, since only resnet18_places365.onnx itself gets
      # deployed (learned the hard way: onnxruntime fails at startup on the
      # box if the sidecar isn't copied alongside it).
      merged = onnx.load('resnet18_places365.onnx', load_external_data=True)
      convert_model_from_external_data(merged)
      onnx.save_model(merged, 'resnet18_places365.onnx')
      "

  then place the resulting `resnet18_places365.onnx` in this directory
  before running `ansible-playbook -i inventory.ini backend.yml`.

- `orientation.onnx` — required by the orientation-service task "Deploy
  orientation detection ONNX model" in `backend.yml`. ternaus/check_orientation
  only publishes a PyTorch checkpoint (fetched automatically from its GitHub
  release the first time `create_model` runs), so export it yourself (see
  `export_orientation_model.py`'s docstring for full context):

      pip install torch torchvision timm check_orientation onnx onnxscript
      python3 export_orientation_model.py

  `export_orientation_model.py` already passes `dynamo=False` to
  `torch.onnx.export` — the same external-data sidecar-file pitfall
  documented above for `resnet18_places365.onnx` was hit here too (torch
  2.14's default exporter split this model's ~92MB of weights into a
  `orientation.onnx.data` sidecar); the legacy exporter embeds everything in
  one file instead, so no separate merge step is needed here.

  then place the resulting `orientation.onnx` in this directory before
  running `ansible-playbook -i inventory.ini backend.yml`.
