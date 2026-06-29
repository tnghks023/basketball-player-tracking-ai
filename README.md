# Basketball Player Tracking AI

3x3 basketball video에서 선수를 탐지/추적하고, 공 이동까지 함께 표시하는 포트폴리오용 AI 프로젝트입니다.

기본 출력은 원본 영상 오른쪽에 top-down court view를 붙인 영상입니다.

```text
input/input.mp4 -> output/basketball_topdown_tracking.mp4
```

## Features

- YOLO로 사람과 공 탐지
  - person: COCO class `0`
  - sports ball: COCO class `32`
- ByteTrack 또는 BoT-SORT로 선수 ID 추적
- 선수 발 위치 계산
  - `cx = int((x1 + x2) / 2)`
  - `cy = int(y2)`
- 선수 ID별 최근 60프레임 이동 궤적 표시
- 공 중심점과 공 이동 궤적 표시
- 원본 영상 좌표를 top-down court 좌표로 변환
- 결과 mp4 저장
- 실행 로그 출력

## Project Structure

```text
basketball-player-tracking-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── court_points.json
├── src/
│   ├── main.py
│   ├── tracker.py
│   ├── ball_tracker.py
│   ├── court_mapper.py
│   └── visualizer.py
├── input/
│   └── .gitkeep
└── output/
    └── .gitkeep
```

## Install

Windows PowerShell:

```powershell
cd basketball-player-tracking-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows CMD:

```cmd
.venv\Scripts\activate.bat
```

## Run

Put your video here:

```text
input/input.mp4
```

Run:

```powershell
python src/main.py
```

Output:

```text
output/basketball_topdown_tracking.mp4
```

Useful options:

```powershell
python src/main.py --model yolov8n.pt
python src/main.py --tracker botsort.yaml
python src/main.py --device 0
python src/main.py --device cpu
python src/main.py --conf 0.25 --ball-conf 0.08
python src/main.py --imgsz 1280 --ball-conf 0.05
```

## Top-Down Court Calibration

Top-down 변환은 `config/court_points.json`의 `source_points`를 사용합니다.

처음에는 `source_points`가 비어 있습니다. 이 상태에서도 실행은 되지만, 프레임 전체를 코트라고 가정하는 임시 모드라서 정확하지 않습니다.

정확하게 만들려면 입력 영상 첫 프레임에서 코트의 4개 꼭짓점 좌표를 찍어야 합니다.

좌표 클릭 도구를 실행합니다.

```powershell
python src/calibrate_court.py
```

창이 뜨면 아래 순서대로 클릭합니다.

```text
top-left -> top-right -> bottom-right -> bottom-left
```

그 다음 `S`를 누르면 `config/court_points.json`에 저장됩니다. 다시 찍고 싶으면 `R`, 종료하려면 `ESC`를 누릅니다.

순서:

```text
top-left, top-right, bottom-right, bottom-left
```

예시:

```json
{
  "source_points": [
    [320, 180],
    [1380, 170],
    [1670, 910],
    [120, 930]
  ],
  "court_width": 600,
  "court_height": 450
}
```

좌표를 넣은 뒤 다시 실행합니다.

```powershell
python src/main.py
```

카메라가 고정된 영상일수록 top-down 변환이 잘 맞습니다. 카메라가 계속 움직이면 프레임마다 코트 기준점이 달라져서 난이도가 올라갑니다.

3x3는 반코트 경기이므로 top-down 화면은 3x3 half court 형태로 그립니다.

## GPU Setup

기본값은 `--device auto`입니다.

- CUDA 지원 PyTorch가 있으면 GPU 0번을 사용합니다.
- CUDA가 안 잡히면 CPU로 자동 실행합니다.

RTX 2070 Super를 사용하려면 CUDA 지원 PyTorch가 필요합니다.

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

확인:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

## GitHub Upload

`.gitignore`에서 아래 파일은 GitHub에 올라가지 않게 제외했습니다.

- `.venv/`
- `input/*`
- `output/*`
- `*.pt`
- `__pycache__/`

처음 GitHub에 올리는 순서:

```powershell
git init
git add .
git commit -m "Initial basketball tracking project"
git branch -M main
```

GitHub 웹사이트에서 새 repository를 만든 뒤, 표시되는 repository URL을 사용합니다.

HTTPS 예시:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/basketball-player-tracking-ai.git
git push -u origin main
```

SSH 예시:

```powershell
git remote add origin git@github.com:YOUR_USERNAME/basketball-player-tracking-ai.git
git push -u origin main
```

이미 remote를 잘못 연결했다면:

```powershell
git remote -v
git remote set-url origin https://github.com/YOUR_USERNAME/basketball-player-tracking-ai.git
```

## Notes

COCO 기본 YOLO 모델은 농구공을 항상 잘 찾지는 못합니다. 공이 작거나 빠르게 움직이면 놓치는 프레임이 생길 수 있습니다. 먼저 아래처럼 더 큰 추론 크기와 낮은 공 confidence를 사용해보세요.

```powershell
python src/main.py --imgsz 1280 --ball-conf 0.05
```

포트폴리오 고도화 단계에서는 농구공 데이터로 YOLO를 fine-tuning하거나, Kalman Filter로 공 위치를 보간하면 결과가 더 좋아집니다.
