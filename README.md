# Detecção de Incêndios em Imagens de Satélite com Redes Neurais Convolucionais

Orlando Akio Morii Cardoso RM98067
Pedro Henrique Alves Guariente RM550301
David de Medeiros Pacheco Junior RM551462
Kaique Maia Reis Silva RM552112

-----

## Descrição do Projeto

Este projeto foi desenvolvido para a disciplina de Applied Computer Vision.

A proposta consiste em utilizar Redes Neurais Convolucionais (CNNs) treinadas do zero para identificar incêndios em imagens de satélite, contribuindo para sistemas de monitoramento ambiental baseados em tecnologias espaciais.

A solução está alinhada ao contexto da Indústria Espacial, onde satélites de observação terrestre são amplamente utilizados para monitoramento de áreas florestais, prevenção de desastres ambientais e suporte à tomada de decisão por órgãos governamentais.

## Problema

O monitoramento de incêndios em grandes áreas geográficas é uma tarefa complexa e custosa quando realizada manualmente.

A utilização de técnicas de Visão Computacional permite automatizar a análise de imagens de satélite, identificando rapidamente possíveis focos de incêndio.

## Dataset

O dataset utilizado contém imagens de satélite divididas em duas classes:

* Wildfire
* No Wildfire

### Distribuição

| Conjunto   | Wildfire | No Wildfire |
| ---------- | -------- | ----------- |
| Train      | 15750    | 14500       |
| Validation | 3480     | 2820        |
| Test       | 3480     | 2819        |

As imagens foram redimensionadas para 128x128 pixels e normalizadas para valores entre 0 e 1.

## Arquitetura 1

CNN composta por:

* Conv2D (32 filtros)
* MaxPooling
* Conv2D (64 filtros)
* MaxPooling
* Conv2D (128 filtros)
* MaxPooling
* Flatten
* Dense (128)
* Dropout (0.5)
* Dense (1 - Sigmoid)

### Resultado

* Accuracy Teste: 97.08%
* Loss Teste: 0.0813

## Arquitetura 2

CNN composta por:

* Conv2D (32)
* Conv2D (32)
* MaxPooling
* Conv2D (64)
* Conv2D (64)
* MaxPooling
* Conv2D (128)
* MaxPooling
* Flatten
* Dense (256)
* Dropout (0.5)
* Dense (1 - Sigmoid)

### Resultado

* Accuracy Teste: 96.21%
* Loss Teste: 0.1175

## Comparação dos Modelos

| Métrica        |    Modelo 1 |    Modelo 2 |
| -------------- | ----------: | ----------: |
| Accuracy Teste |      97.08% |      96.21% |
| Loss Teste     |      0.0813 |      0.1175 |
| Parâmetros     | 3.3 milhões | 5.6 milhões |

O Modelo 1 apresentou melhor desempenho e menor custo computacional, sendo escolhido como modelo final.

## Matriz de Confusão

Resultados do modelo final:

* Verdadeiros Negativos: 2775
* Falsos Positivos: 45
* Falsos Negativos: 237
* Verdadeiros Positivos: 3242

## Como Executar

    -Instalar dependências:
        pip install -r requirements.txt

    -Treinar modelo:
        python treinamento.py

    -Executar predição:
        python previsao.py

## Tecnologias Utilizadas

* Python
* TensorFlow / Keras
* NumPy
* Matplotlib
* Scikit-Learn
* Seaborn

-----

## Conclusão

Os resultados demonstram que Redes Neurais Convolucionais treinadas do zero podem identificar incêndios em imagens de satélite com elevada precisão, alcançando mais de 97% de acurácia no conjunto de teste. A solução possui potencial para integração em sistemas de monitoramento ambiental baseados em satélites.
