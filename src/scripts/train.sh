#!/usr/bin/env bash

# StockwellMambaV1((224, 224), 3, 64, 4, 16) 모델 및 ImageNet-1K 데이터셋 기준
# Image Reconstruction (Self-Supervised / Auto-Encoding) 학습 설정

MODEL_NAME="stockwell_mamba-224x224-3-64-4-16"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 하이퍼파라미터 설정
BATCH_SIZE=128
WEIGHT_DECAY=0.05
LEARNING_RATE=1e-3
EPOCHS=100
DATA_PATH=$1 # 실제 데이터셋 경로로 변경 필요

# 출력 디렉토리 생성
OUTPUT_DIR="./output/${MODEL_NAME}_${TIMESTAMP}"
mkdir -p $OUTPUT_DIR

echo "Training ${MODEL_NAME} on ImageNet-1K..."
echo "Output Directory: ${OUTPUT_DIR}"

# Python 3.14 / Torch 2.9+ 호환 실행
# torch.distributed.launch는 최신 버전에서 torchrun을 권장하지만, 
# 기존 스크립트 호환성을 위해 module 실행 방식을 유지하되 인자들을 구체화함.

python -m torch.distributed.launch \
    --nproc_per_node=8 \
    --use_env \
    --master_port=29500 \
    src/scripts/main.py \
    --model "${MODEL_NAME}" \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --weight-decay $WEIGHT_DECAY \
    --lr $LEARNING_RATE \
    --num_workers 8 \
    --data-path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --print-freq 50