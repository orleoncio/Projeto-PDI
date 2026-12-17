# Tabelas da Inception V3 E3

## Artigo, E1, E2 e E3

Cada célula mostra **acurácia / F1** em porcentagem. Para E1, E2 e E3, o F1 é macro e os modelos usam as estatísticas de BatchNorm do checkpoint original. A coluna do artigo reproduz o F1 publicado na Tabela 3. Os deltas em pontos percentuais usam os valores anteriores ao arredondamento. [Artigo de referência](https://seer.ufrgs.br/rita/article/download/143545/94886/649352) · [Métricas da rodada](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/summary.csv)

| Cenário | Artigo | E1 · 30 épocas | E2 · 60 épocas | E3 · 60 épocas ImageNet | Δ acurácia E3 − E2 | Δ F1 E3 − E2 |
|---|---:|---:|---:|---:|---:|---:|
| Original + SGD | 97,83 / 97,45 | 92,68 / 92,69 | 94,38 / 94,32 | 97,57 / 97,30 | +3,20 pp | +2,98 pp |
| Original + Adam | 97,54 / 97,45 | 95,00 / 94,80 | 97,39 / 97,22 | 96,07 / 95,25 | −1,32 pp | −1,96 pp |
| Expansão de contraste + SGD | 96,54 / 96,27 | 90,96 / 91,37 | 93,05 / 93,27 | **97,94 / 97,88** | +4,89 pp | +4,61 pp |
| Expansão de contraste + Adam | 96,65 / 96,38 | 93,86 / 93,97 | 88,97 / 89,56 | 96,29 / 96,11 | **+7,32 pp** | **+6,55 pp** |
| Equalização de histograma + SGD | 95,29 / 94,95 | 58,35 / 58,61 | 92,57 / 92,99 | 96,07 / 95,85 | +3,49 pp | +2,87 pp |
| Equalização de histograma + Adam | 95,04 / 94,64 | 90,81 / 90,42 | 92,43 / 92,58 | 96,21 / 96,20 | +3,79 pp | +3,62 pp |
| **Média dos seis cenários** | **96,48 / 96,19** | **86,94 / 86,98** | **93,13 / 93,32** | **96,69 / 96,43** | **+3,56 pp** | **+3,11 pp** |

A E3 superou a E2 em cinco dos seis cenários e o artigo em três dos seis na época 60. A comparação principal do pré-treinamento é E2 × E3, que usa a mesma divisão e os mesmos parâmetros de treino. A E1 e o artigo contextualizam a reprodução.

## Época 30 e melhor época pela validação

As duas primeiras colunas mostram checkpoints da época 30 de treinos planejados para 60 épocas. Nas duas últimas, o número antes dos parênteses identifica a época escolhida pela validação em cada edição, seguido de **acurácia / F1 macro de teste**. A escolha usa maior acurácia de validação, menor loss e primeira época como desempates. [Comparações por checkpoint](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/comparisons.csv)

| Cenário | E2 · época 30 | E3 · época 30 | E2 · melhor época | E3 · melhor época |
|---|---:|---:|---:|---:|
| Original + SGD | 91,47 / 91,17 | 97,46 / 97,37 | 50 (95,15 / 94,95) | 56 (98,09 / 98,13) |
| Original + Adam | 95,70 / 95,61 | 96,91 / 96,52 | 46 (96,58 / 96,50) | 44 (**98,20 / 98,05**) |
| Expansão de contraste + SGD | 90,59 / 90,90 | 96,69 / 96,58 | 56 (94,38 / 94,19) | 33 (97,50 / 97,41) |
| Expansão de contraste + Adam | 90,15 / 90,58 | 95,74 / 95,50 | 55 (95,96 / 95,71) | 58 (97,83 / 97,77) |
| Equalização de histograma + SGD | 90,33 / 90,63 | 95,62 / 95,44 | 52 (94,23 / 94,21) | 59 (97,17 / 96,98) |
| Equalização de histograma + Adam | 46,65 / 46,13 | 90,07 / 90,11 | 44 (95,18 / 95,01) | 45 (96,95 / 96,70) |

## Referências históricas de BatchNorm

A tabela abaixo reúne somente os resultados recalibrados publicados da E1 e da E2, em **acurácia / F1 macro de teste**. O relatório da E3 contém apenas os resultados com a BatchNorm original. [Histórico da E1](tabelas_apresentacao_inception_v3.md) · [Histórico da E2](tabelas_apresentacao_inception_v3_e2.md)

| Cenário | E1 · época 30 recalibrada | E2 · época 60 recalibrada |
|---|---:|---:|
| Original + SGD | 93,12 / 93,05 | 94,71 / 94,66 |
| Original + Adam | 96,03 / 95,82 | 97,50 / 97,36 |
| Expansão de contraste + SGD | 93,31 / 93,23 | 94,56 / 94,69 |
| Expansão de contraste + Adam | 95,66 / 95,60 | 96,65 / 96,52 |
| Equalização de histograma + SGD | 91,65 / 91,88 | 94,49 / 94,41 |
| Equalização de histograma + Adam | 94,01 / 93,59 | 94,89 / 94,68 |

## Análises fatoriais descritivas

Os fatoriais 2² usam os fatores A e B por edição. Os fatoriais 2³ acrescentam a inicialização. Cada experimento usa a acurácia de teste das épocas fixas 30 e 60, calculadas separadamente.

| Fator | Nível − | Nível + |
|---|---|---|
| A · Otimizador | SGD | Adam |
| B · Pré-processamento, experimento I | Original | Expansão de contraste |
| B · Pré-processamento, experimento II | Equalização de histograma | Expansão de contraste |
| C · Inicialização | Aleatória (E2) | ImageNet (E3) |

O coeficiente de cada termo é a média das respostas em porcentagem multiplicadas pelo produto dos sinais dos fatores do termo. O efeito é duas vezes o coeficiente. A contribuição percentual divide o quadrado do coeficiente pela soma dos quadrados dos termos. Os 52 termos auditados incluem os efeitos principais e as interações das duas épocas. [Dados completos dos fatoriais](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/factorial.csv)

**Fatorial 2² na época 60.** Cada célula traz efeito em pp e contribuição em porcentagem.

| Experimento | Edição | A | B | AB |
|---|---|---:|---:|---:|
| I | E2 | −0,53 / 0,78% | −4,87 / 64,83% | −3,55 / 34,39% |
| I | E3 | −1,58 / 96,45% | +0,29 / 3,34% | −0,07 / 0,21% |
| II | E2 | −2,11 / 42,34% | −1,49 / 21,01% | −1,97 / 36,65% |
| II | E3 | −0,75 / 24,39% | +0,97 / 40,76% | −0,90 / 34,84% |

**Fatorial 2³ na época 60.** Cada célula traz efeito em pp e contribuição em porcentagem.

| Termo | Experimento I | Experimento II |
|---|---:|---:|
| A | −1,06 / 3,49% | −1,43 / 6,81% |
| B | −2,29 / 16,37% | −0,26 / 0,22% |
| C | **+3,52 / 38,74%** | **+4,87 / 78,65%** |
| AB | −1,81 / 10,25% | −1,43 / 6,81% |
| AC | −0,52 / 0,86% | +0,68 / 1,53% |
| BC | +2,58 / 20,85% | +1,23 / 5,03% |
| ABC | +1,74 / 9,43% | +0,53 / 0,94% |

A análise é descritiva, com uma execução por condição e controle histórico. [Metodologia e limitações](inception_v3_transfer_learning.md)
