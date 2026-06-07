from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "archive"

erros = []

for arquivo in DATASET_DIR.rglob("*.jpg"):
    try:
        imagem = tf.io.read_file(str(arquivo))
        tf.image.decode_jpeg(imagem, channels=3)
    except Exception as e:
        erros.append((arquivo, str(e)))
        print(f"ERRO: {arquivo}")

print(f"\nTotal de erros: {len(erros)}")