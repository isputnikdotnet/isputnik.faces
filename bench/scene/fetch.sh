#!/usr/bin/env bash
# Fetches the candidate scene models (ONNX exports) for the benchmark.
set -u
cd "$(dirname "$0")/models"
get() { # repo file
  mkdir -p "$1/$(dirname "$2")"
  if [ -s "$1/$2" ]; then echo "have $1/$2"; return; fi
  curl -sSL --fail -m 3600 -o "$1/$2.part" "https://huggingface.co/$1/resolve/main/$2" && mv "$1/$2.part" "$1/$2" && echo "ok   $1/$2" || { rm -f "$1/$2.part"; echo "MISS $1/$2"; }
}
for repo in Xenova/clip-vit-base-patch32 Xenova/clip-vit-base-patch16 Xenova/siglip-base-patch16-224; do
  for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json onnx/vision_model.onnx onnx/text_model.onnx; do get "$repo" "$f"; done
done
get Xenova/clip-vit-base-patch32 onnx/vision_model_quantized.onnx
get Xenova/clip-vit-base-patch32 onnx/text_model_quantized.onnx
get Xenova/siglip-base-patch16-224 onnx/vision_model_quantized.onnx
get Xenova/siglip-base-patch16-224 onnx/text_model_quantized.onnx
echo DONE
