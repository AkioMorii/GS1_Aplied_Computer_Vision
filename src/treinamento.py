from pathlib import Path
import tensorflow as tf

# ======================
# CONFIGURAÇÕES
# ======================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "archive"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# ======================
# DATASETS
# ======================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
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
# OTIMIZAÇÃO DE PERFORMANCE
# ======================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
valid_ds = valid_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ======================
# CNN TREINADA DO ZERO
# ======================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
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
# GRÁFICOS
# ======================

import matplotlib.pyplot as plt

RESULTADOS_DIR = BASE_DIR / "resultados"
RESULTADOS_DIR.mkdir(exist_ok=True)

# Accuracy

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Treino"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validação"
)

plt.title("Accuracy")
plt.xlabel("Épocas")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    RESULTADOS_DIR / "grafico_accuracy.png"
)

plt.close()

# Loss

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Treino"
)

plt.plot(
    history.history["val_loss"],
    label="Validação"
)

plt.title("Loss")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    RESULTADOS_DIR / "grafico_loss.png"
)

plt.close()

print("\nGráficos salvos!")

# ======================
# SALVAR MODELO
# ======================

MODELO_DIR = BASE_DIR / "modelo"
MODELO_DIR.mkdir(exist_ok=True)

model.save(
    MODELO_DIR / "modelo_incendio.keras"
)

print("\nModelo salvo com sucesso!")

# ======================
# TESTE FINAL
# ======================

loss, accuracy = model.evaluate(test_ds)

print(f"\nLoss teste: {loss:.4f}")
print(f"Acurácia teste: {accuracy:.4f}")

# ======================
# MATRIZ DE CONFUSÃO
# ======================

import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

y_true = []
y_pred = []

for imagens, labels in test_ds:

    predicoes = model.predict(
        imagens,
        verbose=0
    )

    predicoes = (
        predicoes > 0.5
    ).astype(int)

    y_true.extend(
        labels.numpy().astype(int).flatten()
    )

    y_pred.extend(
        predicoes.flatten()
    )

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Wildfire", "Wildfire"],
    yticklabels=["No Wildfire", "Wildfire"]
)

plt.title("Matriz de Confusão")
plt.xlabel("Predição")
plt.ylabel("Valor Real")

plt.savefig(
    RESULTADOS_DIR / "matriz_confusao.png"
)

plt.show()

print("\nMatriz de confusão salva!")