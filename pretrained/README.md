# ImageNet backbone

Put the ImageNet ResNet-34 weights (`timm/resnet34.tv_in1k`) here as `resnet34.safetensors`:

```bash
wget https://huggingface.co/timm/resnet34.tv_in1k/resolve/main/model.safetensors -O pretrained/resnet34.safetensors
```

The loader (`certscd/models/resnet.py`) checks every parameter name and shape and drops the ImageNet classifier.
