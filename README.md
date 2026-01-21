# StockwellMambaV1

**StockwellMambaV1**은 이미지를 주파수-시간(공간) 영역으로 변환하는 **DOST(Discrete Orthogonal Stockwell Transform)**와 복소수 연산을 지원하는 **State Space Model(Mamba)**을 결합한 차세대 비전 모델입니다. 

## 📌 주요 특징 (Key Features)

1.  **FastDOST2D (이산 직교 스톡웰 변환)**
    * 이미지를 주파수 대역별(Dyadic Partitioning)로 분할하여 위상 보정(Phase Correction)을 수행합니다.
    * `BijectiveTensorMorphism` 인터페이스를 통해 역변환(Inverse) 시 원본 이미지를 완벽하게 복원(Residual)할 수 있는 구조를 갖췄습니다.

2.  **Complex-Valued 2D Mamba**
    * 복소수 영역에서의 선택적 스캔(Selective Scan)을 구현하여 위상 정보 손실을 최소화합니다.
    * **4-Directional Scanning**: 이미지를 4방향(정방향, 역방향, 전치 정방향, 전치 역방향)으로 스캔하여 2D 공간 정보를 효과적으로 학습합니다.

3.  **Modern Python & PyTorch**
    * Python 3.14 및 PyTorch 2.9+ 환경에 최적화된 최신 문법(Generic Type Alias 등)을 사용했습니다.

## 🛠 설치 (Installation)

이 프로젝트는 **Python 3.14 이상**을 필요로 합니다.

```bash
# 소스 코드를 클론한 후
pip install .
```

## Dependencies (`pyproject.toml`):
* python >= 3.14
    * torch >= 2.9
    * torchvision >= 0.24
    * safetensors

## 🚀 사용법 (Usage)
`StockwellMambaV1`은 입력 이미지를 주파수 영역으로 변환하여 처리한 후, 다시 이미지 영역으로 복원하여 반환합니다.
```python
import torch
from stockwell_mamba.v1 import StockwellMambaV1

# 1. 모델 초기화
# img_size: 입력 이미지 크기 (DOST 파티셔닝을 위해 필요)
model = StockwellMambaV1(
    img_size=(224, 224),
    in_chans=3,
    embed_dim=64,
    depth=4,
    state_dim=16
)

# 2. 더미 데이터 생성 (Batch, Channel, Height, Width)
x = torch.randn(1, 3, 224, 224)

# 3. 순전파 (Forward)
# 내부적으로 FastDOST2D 변환 -> Complex Core 처리 -> 역변환 과정을 거침
y = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {y.shape}") # (1, 3, 224, 224)
```

## 🏗 아키텍처 개요 (Architecture)
모델은 크게 `ModuleWrapper`를 통해 변환기(Morphism)와 코어(Core)가 결합된 형태입니다.
1. **Input Image** ($x$)
2. **FastDOST2D Transform**: FFT 및 위상 보정을 통해 주파수-공간 특징 추출
3. **Complex Embedding**: 실수/허수 채널 투영
4. **StockwellMambaV1Core**:
    * Positional Embedding (Complex)
    * Stack of `ComplexMambaBlock2D` (SSM)
5. **Inverse FastDOST2D**: 주파수 영역 특징을 다시 이미지 공간으로 변환
6. **Residual Connection**: $x + Recon(x)$

## 📜 라이선스 (License)
이 프로젝트는 GNU LGPLv2.1+ 라이선스를 따릅니다. 자세한 내용은 LICENSE 파일을 참고하세요.