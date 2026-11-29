#!/usr/bin/env bash
# The benchmark's models, into models/ (ignored). Pinned revisions.
set -euo pipefail
mkdir -p models
DET=https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d
REC=https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/9a32171fc5718746875e1a261818884517975013
curl -sL -o models/det.onnx "$DET/inference.onnx"
curl -sL -o models/rec.onnx "$REC/inference.onnx"
curl -sL -o models/rec.yml "$REC/inference.yml"
sha256sum -c <<SUMS
a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d  models/det.onnx
b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd  models/rec.onnx
025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a  models/rec.yml
SUMS
