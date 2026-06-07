from pathlib import Path
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ======================
# CAMINHOS
# ======================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELO_PATH = (
    BASE_DIR /
    "modelo" /
    "modelo_incendio.keras"
)

# ======================
# CARREGAR MODELO
# ======================

print("Carregando modelo...")

model = tf.keras.models.load_model(
    MODELO_PATH
)

print("Modelo carregado com sucesso!")

# ======================
# ESCOLHER IMAGEM
# ======================

imagem_path = input(
    "\nDigite o caminho da imagem: "
).strip()

imagem_path = Path(imagem_path)

if not imagem_path.exists():
    print("\nImagem não encontrada!")
    exit()

# ======================
# PROCESSAMENTO
# ======================

img = Image.open(imagem_path)

img_rgb = img.convert("RGB")

img_resize = img_rgb.resize(
    (128, 128)
)

img_array = np.array(
    img_resize,
    dtype=np.float32
)

img_array = img_array / 255.0

img_array = np.expand_dims(
    img_array,
    axis=0
)

# ======================
# PREVISÃO
# ======================

pred = model.predict(
    img_array,
    verbose=0
)

probabilidade = float(pred[0][0])

# ======================
# RESULTADO
# ======================

if probabilidade >= 0.5:
    classe = "WILDFIRE"
else:
    classe = "NO WILDFIRE"

print("\n===== RESULTADO =====")
print(f"Classe: {classe}")
print(f"Probabilidade: {probabilidade:.4f}")

# ======================
# EXIBIR IMAGEM
# ======================

plt.figure(figsize=(6, 6))

plt.imshow(img_rgb)

plt.title(
    f"{classe}\nProbabilidade: {probabilidade:.4f}"
)

plt.axis("off")

plt.show()