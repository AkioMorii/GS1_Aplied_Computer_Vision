from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "archive"

arquivos_corrompidos = []

for arquivo in DATASET_DIR.rglob("*.jpg"):
    try:
        with Image.open(arquivo) as img:
            img.verify()
    except Exception:
        arquivos_corrompidos.append(arquivo)

print(f"\nEncontrados {len(arquivos_corrompidos)} arquivos corrompidos:\n")

for arquivo in arquivos_corrompidos:
    print(arquivo)