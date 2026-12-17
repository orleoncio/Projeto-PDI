# Tabelas para apresentação · Inception V3 E1

## Configuração experimental

| Parâmetro | Valor |
|---|---|
| Arquitetura | Inception V3 |
| Épocas | 30 |
| Batch size | 32 |
| Seed | 42 |
| Classes | 6 |
| Treinamento | 10.877 imagens |
| Validação | Sem partição dedicada |
| Teste | 2.720 imagens |
| Experimentos originais | 6 |
| Modelos recalibrados | 6 |

## Resultados comparativos

| Cenário | Acurácia original (%) | Acurácia recalibrada (%) | Δ acurácia (pp) | F1 macro original (%) | F1 macro recalibrado (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 92,68 | 93,12 | 0,44 | 92,69 | 93,05 |
| Original + Adam | 95,00 | 96,03 | 1,03 | 94,80 | 95,82 |
| Expansão de contraste + SGD | 90,96 | 93,31 | 2,35 | 91,37 | 93,23 |
| Expansão de contraste + Adam | 93,86 | 95,66 | 1,80 | 93,97 | 95,60 |
| Equalização de histograma + SGD | 58,35 | 91,65 | 33,30 | 58,61 | 91,88 |
| Equalização de histograma + Adam | 90,81 | 94,01 | 3,20 | 90,42 | 93,59 |

## Métricas completas

Valores em porcentagem. Precisão, recall e F1 são médias macro.

| Cenário | Acurácia original | Precisão original | Recall original | F1 original | Acurácia recalibrada | Precisão recalibrada | Recall recalibrado | F1 recalibrado |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 92,68 | 93,30 | 92,18 | 92,69 | 93,12 | 93,58 | 92,69 | 93,05 |
| Original + Adam | 95,00 | 95,19 | 94,58 | 94,80 | 96,03 | 95,82 | 95,84 | 95,82 |
| Expansão de contraste + SGD | 90,96 | 92,41 | 91,41 | 91,37 | 93,31 | 93,71 | 93,08 | 93,23 |
| Expansão de contraste + Adam | 93,86 | 94,02 | 94,34 | 93,97 | 95,66 | 95,53 | 95,79 | 95,60 |
| Equalização de histograma + SGD | 58,35 | 72,23 | 61,64 | 58,61 | 91,65 | 91,88 | 91,95 | 91,88 |
| Equalização de histograma + Adam | 90,81 | 91,15 | 89,97 | 90,42 | 94,01 | 93,75 | 93,46 | 93,59 |

## Análise Fatorial 2²

| Fonte | Experimento | Otimizador A (%) | Pré-processamento B (%) | Interação AB (%) |
| --- | ---: | ---: | ---: | ---: |
| Artigo | I | 0,66 | 96,11 | 3,24 |
| Artigo | II | 0,24 | 98,21 | 1,56 |
| E1 · BatchNorm original | I | 76,19 | 22,87 | 0,94 |
| E1 · BatchNorm original | II | 36,82 | 37,45 | 25,73 |
| E1 · BatchNorm recalibrada | I | 98,79 | 0,12 | 1,09 |
| E1 · BatchNorm recalibrada | II | 66,92 | 33,08 | 0,00 |

## Principais resultados

- Melhor acurácia original: 95,00%.
- Melhor acurácia recalibrada: 96,03%.
- Melhor F1-score macro: 95,82%.
- Maior ganho por recalibração: 33,31 pontos percentuais no diagnóstico de Equalização de histograma + SGD.
- Parâmetros treináveis modificados na recalibração: zero.

## Observações

A recalibração foi uma análise exploratória após a avaliação inicial no teste. O ganho de 33,31 pontos percentuais usa as acurácias do diagnóstico. A tabela mostra 33,30 pontos percentuais, calculados no CSV comparativo a partir da acurácia original já arredondada.

A E1 manteve uma imagem binariamente duplicada nas partições de treino e teste. A E2 excluiu a cópia do treino e acrescentou validação. O fatorial da E1 é descritivo, com uma execução por condição. [Relatório técnico da E1](descobertas_inception_v3_artigo.md) · [Diagnóstico da BatchNorm](../../results/inception_v3/30_epochs/metrics/inception_v3_batchnorm_diagnostic.csv)
