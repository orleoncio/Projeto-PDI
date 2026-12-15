# Tabelas para apresentação · Inception V3 E2

O grupo `v2-60epochs` contém seis cenários. As porcentagens abaixo vêm dos arquivos de avaliação final. Os valores foram arredondados apenas para exibição. [Resumo](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/summary.csv) · [Relatório científico](inception_v3_60epochs.md)

## Artigo × E1 × E2

A tabela mostra acurácia de teste. E1 e E2 usam as estatísticas de BatchNorm dos checkpoints originais. A coluna do artigo segue a Tabela 3. A E1 treinou por 30 épocas, sem partição de validação, e a E2 treinou por 60 épocas com divisão auditada. Os resultados da E2 na época 60 com BatchNorm original servem como referência para a comparação com a E3. [Dados de referência](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/baselines.csv) · [Artigo](https://doi.org/10.22456/2175-2745.143545) · [Comparação com a E3](tabelas_apresentacao_inception_v3_e3.md)

| Cenário | Artigo | E1 · 30 épocas | E2 · Época 60 |
| --- | ---: | ---: | ---: |
| Original + SGD | 97,83% | 92,68% | 94,38% |
| Original + Adam | 97,54% | 95,00% | 97,39% |
| Expansão de contraste + SGD | 96,54% | 90,96% | 93,05% |
| Expansão de contraste + Adam | 96,65% | 93,86% | 88,97% |
| Equalização de histograma + SGD | 95,29% | 58,35% | 92,57% |
| Equalização de histograma + Adam | 95,04% | 90,81% | 92,43% |

## Comparação das épocas 30 e 60 dentro da E2

Acurácia de teste, com deltas calculados a partir dos valores integrais. [Contrastes de todos os indicadores](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/comparisons.csv)

| Cenário | 30 · Original | 60 · Original | Δ original (p.p.) | 30 · Recalibrada | 60 · Recalibrada | Δ recalibrada (p.p.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 91,47% | 94,38% | +2,90 | 92,98% | 94,71% | +1,73 |
| Original + Adam | 95,70% | 97,39% | +1,69 | 96,54% | 97,50% | +0,96 |
| Expansão de contraste + SGD | 90,59% | 93,05% | +2,46 | 92,50% | 94,56% | +2,06 |
| Expansão de contraste + Adam | 90,15% | 88,97% | -1,18 | 94,74% | 96,65% | +1,91 |
| Equalização de histograma + SGD | 90,33% | 92,57% | +2,24 | 92,43% | 94,49% | +2,06 |
| Equalização de histograma + Adam | 46,65% | 92,43% | +45,77 | 94,63% | 94,89% | +0,26 |

## Efeito da recalibração

Diferença de acurácia de teste da variante recalibrada em relação à original.

| Cenário | Δ época 30 (p.p.) | Δ época 60 (p.p.) |
| --- | ---: | ---: |
| Original + SGD | +1,51 | +0,33 |
| Original + Adam | +0,85 | +0,11 |
| Expansão de contraste + SGD | +1,91 | +1,51 |
| Expansão de contraste + Adam | +4,60 | +7,68 |
| Equalização de histograma + SGD | +2,10 | +1,91 |
| Equalização de histograma + Adam | +47,98 | +2,46 |

## Indicadores de teste na época 60

| Cenário | BatchNorm | Acurácia | Precisão macro | Recall macro | F1 macro |
| --- | --- | ---: | ---: | ---: | ---: |
| Original + SGD | Original | 94,38% | 94,49% | 94,21% | 94,32% |
| Original + SGD | Recalibrada | 94,71% | 94,83% | 94,52% | 94,66% |
| Original + Adam | Original | 97,39% | 97,08% | 97,37% | 97,22% |
| Original + Adam | Recalibrada | 97,50% | 97,26% | 97,45% | 97,36% |
| Expansão de contraste + SGD | Original | 93,05% | 93,88% | 93,04% | 93,27% |
| Expansão de contraste + SGD | Recalibrada | 94,56% | 94,85% | 94,57% | 94,69% |
| Expansão de contraste + Adam | Original | 88,97% | 89,16% | 90,01% | 89,56% |
| Expansão de contraste + Adam | Recalibrada | 96,65% | 96,61% | 96,45% | 96,52% |
| Equalização de histograma + SGD | Original | 92,57% | 93,55% | 92,60% | 92,99% |
| Equalização de histograma + SGD | Recalibrada | 94,49% | 94,80% | 94,06% | 94,41% |
| Equalização de histograma + Adam | Original | 92,43% | 92,93% | 92,37% | 92,58% |
| Equalização de histograma + Adam | Recalibrada | 94,89% | 94,72% | 94,64% | 94,68% |

## Modelos escolhidos pela validação

A coluna de validação registra o critério de escolha da variante. Os quatro indicadores finais vêm do conjunto de teste. [Seleção congelada](../../results/inception_v3/60_epochs/configs/evaluation--v2-60epochs/selection.json)

| Cenário | Época | BatchNorm | Acurácia de validação | Acurácia de teste | Precisão macro de teste | Recall macro de teste | F1 macro de teste |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 50 | Original | 95,68% | 95,15% | 95,03% | 94,87% | 94,95% |
| Original + Adam | 46 | Original | 97,61% | 96,58% | 96,63% | 96,43% | 96,50% |
| Expansão de contraste + SGD | 56 | Recalibrada | 95,50% | 94,89% | 94,90% | 94,65% | 94,77% |
| Expansão de contraste + Adam | 55 | Recalibrada | 96,78% | 96,25% | 96,45% | 95,57% | 95,98% |
| Equalização de histograma + SGD | 52 | Recalibrada | 94,49% | 95,18% | 95,09% | 94,99% | 95,04% |
| Equalização de histograma + Adam | 44 | Recalibrada | 96,51% | 96,54% | 96,13% | 96,61% | 96,35% |

## Generalização e tempo

Os gaps usam a acurácia de treino medida em avaliação determinística. O tempo soma treino e validação durante as 60 épocas.

| Cenário | Acurácia treino | Acurácia validação | Acurácia teste | Gap treino–val. (p.p.) | Gap treino–teste (p.p.) | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 97,68% | 95,68% | 95,15% | 2,00 | 2,53 | 52 min 33 s |
| Original + Adam | 98,46% | 97,61% | 96,58% | 0,85 | 1,88 | 46 min 41 s |
| Expansão de contraste + SGD | 97,65% | 95,50% | 94,89% | 2,15 | 2,76 | 46 min 17 s |
| Expansão de contraste + Adam | 98,29% | 96,78% | 96,25% | 1,51 | 2,04 | 47 min 24 s |
| Equalização de histograma + SGD | 98,26% | 94,49% | 95,18% | 3,78 | 3,08 | 48 min 24 s |
| Equalização de histograma + Adam | 98,65% | 96,51% | 96,54% | 2,14 | 2,11 | 48 min 34 s |

## Fatorial 2²

Contribuições relativas para a variação da acurácia de teste. I compara original e contraste, e II compara equalização e contraste. [Coeficientes, efeitos e contribuições das 18 combinações](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/factorial.csv)

| Experimento | Fonte | Otimizador | Pré-processamento | Interação |
| --- | --- | ---: | ---: | ---: |
| I | Artigo | 0,66% | 96,11% | 3,24% |
| I | E2 · Época 60 original | 0,78% | 64,83% | 34,39% |
| I | E2 · Época 60 recalibrada | 94,20% | 3,88% | 1,92% |
| II | Artigo | 0,24% | 98,21% | 1,56% |
| II | E2 · Época 60 original | 42,34% | 21,01% | 36,65% |
| II | E2 · Época 60 recalibrada | 50,04% | 27,06% | 22,90% |

## Curvas e matrizes de confusão

As matrizes PNG mostram o teste da variante escolhida pela validação. Há matrizes 6 × 6 para as três partições em todas as 36 linhas. [Matrizes completas e métricas por classe](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/details.json)

| Cenário | Histórico | Curvas | Matriz de teste |
| --- | --- | --- | --- |
| Original + SGD | [CSV](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/none--sgd--history.csv) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/none--sgd--curves.png) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/none--sgd--confusion.png) |
| Original + Adam | [CSV](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/none--adam--history.csv) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/none--adam--curves.png) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/none--adam--confusion.png) |
| Expansão de contraste + SGD | [CSV](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/contrast_expansion--sgd--history.csv) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/contrast_expansion--sgd--curves.png) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/contrast_expansion--sgd--confusion.png) |
| Expansão de contraste + Adam | [CSV](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/contrast_expansion--adam--history.csv) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/contrast_expansion--adam--curves.png) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/contrast_expansion--adam--confusion.png) |
| Equalização de histograma + SGD | [CSV](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/histogram_equalization--sgd--history.csv) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/histogram_equalization--sgd--curves.png) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/histogram_equalization--sgd--confusion.png) |
| Equalização de histograma + Adam | [CSV](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/histogram_equalization--adam--history.csv) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/histogram_equalization--adam--curves.png) | [PNG](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/histogram_equalization--adam--confusion.png) |
