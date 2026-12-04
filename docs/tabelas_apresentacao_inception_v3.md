# Tabelas para Apresentação — Inception V3

## Configuração experimental

| Parâmetro | Valor |
|---|---|
| Arquitetura | Inception V3 |
| Épocas | 30 |
| Batch size | 32 |
| Seed | 42 |
| Classes | 6 |
| Treinamento | 10.877 imagens |
| Teste | 2.720 imagens |
| Experimentos originais | 6 |
| Modelos recalibrados | 6 |

## Resultados comparativos

| configuration    |   accuracy_original |   accuracy_recalibrated |   accuracy_gain |   f1_score_original |   f1_score_recalibrated |
|:-----------------|--------------------:|------------------------:|----------------:|--------------------:|------------------------:|
| Original + SGD   |               92.68 |                   93.12 |            0.44 |               92.69 |                   93.05 |
| Original + Adam  |               95    |                   96.03 |            1.03 |               94.8  |                   95.82 |
| Contrast + SGD   |               90.96 |                   93.31 |            2.35 |               91.37 |                   93.23 |
| Contrast + Adam  |               93.86 |                   95.66 |            1.8  |               93.97 |                   95.6  |
| Histogram + SGD  |               58.35 |                   91.65 |           33.3  |               58.61 |                   91.88 |
| Histogram + Adam |               90.81 |                   94.01 |            3.2  |               90.42 |                   93.59 |

## Métricas completas

| configuration    |   accuracy_original |   precision_original |   recall_original |   f1_score_original |   accuracy_recalibrated |   precision_recalibrated |   recall_recalibrated |   f1_score_recalibrated |
|:-----------------|--------------------:|---------------------:|------------------:|--------------------:|------------------------:|-------------------------:|----------------------:|------------------------:|
| Original + SGD   |               92.68 |                93.3  |             92.18 |               92.69 |                   93.12 |                    93.58 |                 92.69 |                   93.05 |
| Original + Adam  |               95    |                95.19 |             94.58 |               94.8  |                   96.03 |                    95.82 |                 95.84 |                   95.82 |
| Contrast + SGD   |               90.96 |                92.41 |             91.41 |               91.37 |                   93.31 |                    93.71 |                 93.08 |                   93.23 |
| Contrast + Adam  |               93.86 |                94.02 |             94.34 |               93.97 |                   95.66 |                    95.53 |                 95.79 |                   95.6  |
| Histogram + SGD  |               58.35 |                72.23 |             61.64 |               58.61 |                   91.65 |                    91.88 |                 91.95 |                   91.88 |
| Histogram + Adam |               90.81 |                91.15 |             89.97 |               90.42 |                   94.01 |                    93.75 |                 93.46 |                   93.59 |

## Análise Fatorial 2²

| source       | experiment    |   optimizer_pct |   preprocessing_pct |   interaction_pct |
|:-------------|:--------------|----------------:|--------------------:|------------------:|
| Article      | Experiment I  |            0.66 |               96.11 |              3.24 |
| Article      | Experiment II |            0.24 |               98.21 |              1.56 |
| Original     | Experiment I  |           76.19 |               22.87 |              0.94 |
| Original     | Experiment II |           36.82 |               37.45 |             25.73 |
| Recalibrated | Experiment I  |           98.79 |                0.12 |              1.09 |
| Recalibrated | Experiment II |           66.92 |               33.08 |              0    |

## Principais resultados

- Melhor acurácia original: 95,00%.
- Melhor acurácia recalibrada: 96,03%.
- Melhor F1-score macro: 95,82%.
- Maior ganho por recalibração: 33,31 p.p.
- Parâmetros treináveis modificados na recalibração: zero.

## Observações

A recalibração constitui um estudo complementar exploratório.
Os percentuais fatoriais não representam significância estatística.
Foi identificada uma imagem duplicada entre treino e teste.

[Relatório técnico completo](descobertas_inception_v3_artigo.md)
