# ERA V4 – Session 7 (S7) – CIFAR-10

## Problem (as given)
- Build C1–C2–C3–C4–O on CIFAR-10
- No MaxPooling; last conv uses stride=2
- Use **one** Depthwise-Separable Conv
- Use **one** Dilated Conv
- Use GAP (FC after GAP optional)
- Albumentations: HorizontalFlip, ShiftScaleRotate, CoarseDropout (fill=dataset mean)
- Achieve ≥85% accuracy; Params <200k
- Code modularity; Upload to GitHub

## My Model
- **Depthwise-Separable**: Block C2 (DW 3x3 + PW 1x1)
- **Dilated**: Block C3 (d=2,4,8) to grow RF
- **Last Conv stride=2**: C4 first layer (32→16)
- **GAP → FC(64→10)**
- **Params**: ~192k  
- **RF**: ~47 (>44); auto-printed at start
- **Transforms**: Albumentations (as per spec)

## How to run
```bash
# Windows, from project folder
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python .\main.py --epochs 30 --batch-size 128
