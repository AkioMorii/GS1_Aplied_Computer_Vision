from pathlib import Path
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
)
import matplotlib.pyplot as plt

# ======================
# CAMINHOS
# ======================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "archive"

TRAIN_DIR = DATASET_DIR / "train"
VALID_DIR = DATASET_DIR / "valid"
TEST_DIR = DATASET_DIR / "test"

MODELO_DIR = BASE_DIR / "modelo"
MODELO_DIR.mkdir(exist_ok=True)

RESULTADOS_DIR = BASE_DIR / "resultados"
RESULTADOS_DIR.mkdir(exist_ok=True)

# ======================
# CONFIGURAÇÕES
# ======================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# ======================
# DATASETS
# ======================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

# ======================
# NORMALIZAÇÃO
# ======================

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

train_ds = train_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

valid_ds = valid_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

test_ds = test_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

# ======================
# PERFORMANCE
# ======================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

valid_ds = valid_ds.prefetch(
    buffer_size=AUTOTUNE
)

test_ds = test_ds.prefetch(
    buffer_size=AUTOTUNE
)

# ======================
# CNN MODELO 2
# ======================

model = Sequential([
    Input(shape=(128, 128, 3)),

    Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),
    Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),
    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),
    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),
    MaxPooling2D((2, 2)),

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(
        256,
        activation="relu"
    ),

    Dropout(0.5),

    Dense(
        1,
        activation="sigmoid"
    )
])

# ======================
# COMPILAÇÃO
# ======================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ======================
# RESUMO
# ======================

print("\nMODELO 2\n")
model.summary()

# ======================
# TREINAMENTO
# ======================

print("\nIniciando treinamento...\n")

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=3
)

# ======================
# GRÁFICO ACCURACY
# ======================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Treino"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validação"
)

plt.title("Accuracy Modelo 2")
plt.xlabel("Época")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    RESULTADOS_DIR /
    "modelo2_accuracy.png"
)

plt.close()

# ======================
# GRÁFICO LOSS
# ======================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Treino"
)

plt.plot(
    history.history["val_loss"],
    label="Validação"
)

plt.title("Loss Modelo 2")
plt.xlabel("Época")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    RESULTADOS_DIR /
    "modelo2_loss.png"
)

plt.close()

# ======================
# SALVAR MODELO
# ======================

model.save(
    MODELO_DIR /
    "modelo2_incendio.keras"
)

print("\nModelo 2 salvo com sucesso!")

# ======================
# TESTE FINAL
# ======================

loss, accuracy = model.evaluate(
    test_ds
)

print("\n===== RESULTADOS =====")
print(f"Loss teste: {loss:.4f}")
print(f"Acurácia teste: {accuracy:.4f}")