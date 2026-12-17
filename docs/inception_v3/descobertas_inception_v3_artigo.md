# Inception V3 E1 · Treinamento de 30 épocas

## 1. Objetivo

A primeira edição avalia a influência do pré-processamento e do otimizador na classificação de imagens HEp-2. Os seis modelos partiram de pesos aleatórios e foram avaliados na última época. [Artigo de referência](https://doi.org/10.22456/2175-2745.143545) · [Notebook da E1](../../notebooks/treinamento_inception_v3_colab.ipynb)

## 2. Metodologia

- Arquitetura: Inception V3 do TorchVision.
- Inicialização: aleatória, sem pesos pré-treinados.
- Parâmetros: 21.797.862.
- Camadas Batch Normalization: 94.
- Classificação: seis classes.
- Resolução de entrada: 224 x 224 pixels.
- Treinamento: 10.877 imagens.
- Validação: sem partição dedicada.
- Teste: 2.720 imagens.
- Épocas: 30.
- Batch size: 32.
- Seed: 42.
- GPU: Tesla T4.
- Função de perda: CrossEntropyLoss.
- SGD: learning rate 0,01 e momentum 0,9.
- Adam: learning rate 0,001.
- Weight decay: 0.
- Precisão mista: AMP.
- Classificador auxiliar: desativado.
- Data augmentation: rotações de 90 graus e espelhamentos.
- Sem normalização adicional por canais.
- Avaliação utilizando os pesos da última época.

Foram realizados seis experimentos, combinando três
condições de pré-processamento e dois otimizadores.

## 3. Resultados experimentais

A tabela compara o teste dos pesos da época 30 com o teste dos mesmos pesos após recalibrar a BatchNorm. Os ganhos são expressos em pontos percentuais. [Métricas da avaliação](../../results/inception_v3/30_epochs/metrics/inception_v3_batchnorm_full_comparison.csv)

| Cenário | Acurácia original (%) | Acurácia recalibrada (%) | Δ acurácia (pp) | F1 macro original (%) | F1 macro recalibrado (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 92,68 | 93,12 | 0,44 | 92,69 | 93,05 |
| Original + Adam | 95,00 | 96,03 | 1,03 | 94,80 | 95,82 |
| Expansão de contraste + SGD | 90,96 | 93,31 | 2,35 | 91,37 | 93,23 |
| Expansão de contraste + Adam | 93,86 | 95,66 | 1,80 | 93,97 | 95,60 |
| Equalização de histograma + SGD | 58,35 | 91,65 | 33,30 | 58,61 | 91,88 |
| Equalização de histograma + Adam | 90,81 | 94,01 | 3,20 | 90,42 | 93,59 |

O melhor resultado do protocolo original foi obtido
com imagens originais e Adam: 95,00% de acurácia.

## 4. Investigação da Batch Normalization

A combinação de equalização de histograma e SGD
apresentou inicialmente 58,35% de acurácia de teste.

A avaliação do conjunto de treinamento em modo de
inferência revelou acurácia de apenas 58,99%.

Foram recalibradas as estatísticas acumuladas das
94 camadas Batch Normalization, utilizando exclusivamente
imagens de treinamento, sem data augmentation,
retropropagação ou atualização dos parâmetros treináveis.

A acurácia de teste subiu de 58,3456% para 91,6544%, com ganho de 33,31 pontos percentuais calculado a partir do diagnóstico. A tabela comparativa apresenta 33,30 pontos percentuais porque seu CSV usa 58,35% como acurácia original de referência. [Diagnóstico da BatchNorm](../../results/inception_v3/30_epochs/metrics/inception_v3_batchnorm_diagnostic.csv)

O procedimento foi posteriormente aplicado aos seis
modelos. Todos apresentaram melhoria na acurácia
e no F1-score.

O melhor resultado recalibrado foi Original + Adam,
com 96,03% de acurácia e 95,82% de F1-score macro.

Os resultados fornecem evidências de que as estatísticas
acumuladas da Batch Normalization contribuíram para
a degradação observada durante a inferência.

## 5. Métricas completas

Todos os valores estão em porcentagem. Precisão, recall e F1 são médias macro.

| Cenário | Acurácia original | Precisão original | Recall original | F1 original | Acurácia recalibrada | Precisão recalibrada | Recall recalibrado | F1 recalibrado |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original + SGD | 92,68 | 93,30 | 92,18 | 92,69 | 93,12 | 93,58 | 92,69 | 93,05 |
| Original + Adam | 95,00 | 95,19 | 94,58 | 94,80 | 96,03 | 95,82 | 95,84 | 95,82 |
| Expansão de contraste + SGD | 90,96 | 92,41 | 91,41 | 91,37 | 93,31 | 93,71 | 93,08 | 93,23 |
| Expansão de contraste + Adam | 93,86 | 94,02 | 94,34 | 93,97 | 95,66 | 95,53 | 95,79 | 95,60 |
| Equalização de histograma + SGD | 58,35 | 72,23 | 61,64 | 58,61 | 91,65 | 91,88 | 91,95 | 91,88 |
| Equalização de histograma + Adam | 90,81 | 91,15 | 89,97 | 90,42 | 94,01 | 93,75 | 93,46 | 93,59 |

## 6. Análise Fatorial 2²

O fator A compara SGD e Adam. O fator B compara os pré-processamentos, e AB é a interação entre os fatores.

- Experimento I: Original x Expansão de contraste.
- Experimento II: Equalização x Expansão de contraste.

As contribuições percentuais usam a acurácia de teste de cada tratamento. A tabela distingue o artigo e as duas avaliações da E1. [Resumo fatorial da E1](../../results/inception_v3/30_epochs/metrics/inception_v3_factorial_summary.csv)

| Fonte | Experimento | Otimizador A (%) | Pré-processamento B (%) | Interação AB (%) |
| --- | ---: | ---: | ---: | ---: |
| Artigo | I | 0,66 | 96,11 | 3,24 |
| Artigo | II | 0,24 | 98,21 | 1,56 |
| E1 · BatchNorm original | I | 76,19 | 22,87 | 0,94 |
| E1 · BatchNorm original | II | 36,82 | 37,45 | 25,73 |
| E1 · BatchNorm recalibrada | I | 98,79 | 0,12 | 1,09 |
| E1 · BatchNorm recalibrada | II | 66,92 | 33,08 | 0,00 |

Os resultados recalibrados indicam predominância
da influência do otimizador nos dois experimentos,
divergindo dos resultados publicados no artigo.

## 7. Limitações experimentais

- Uma execução por configuração.
- Ausência de validação independente.
- Ausência de estimativa independente do erro experimental.
- Diferenças metodológicas em relação ao artigo.
- Uma imagem binariamente idêntica entre treino e teste,
  identificada por SHA-256: 0.png, classe 0.
- Os modelos originais foram treinados sem excluir essa
  duplicidade, caracterizando uma limitação por data leakage.
- Os checkpoints não preservam todos os estados aleatórios.
- A recalibração foi motivada pelos resultados de teste
  e constitui uma investigação complementar exploratória.
- A análise fatorial é descritiva e não demonstra
  significância estatística.

## 8. Conclusão

Nas configurações avaliadas, Adam apresentou desempenho
superior ao SGD nos três cenários, antes e depois da
recalibração.

O pré-processamento não garantiu melhoria da classificação.
A expansão de contraste apresentou resultados próximos
aos das imagens originais após a recalibração.

A investigação complementar demonstrou a importância
das estatísticas da Batch Normalization na avaliação
da Inception V3.

Os resultados originais foram preservados separadamente
dos resultados recalibrados.

## 9. Continuação na E2 e na E3

A E2 ampliou os treinos para 60 épocas, excluiu a duplicata da partição de treino e separou uma partição de validação. A E3 reutilizou a divisão da E2 e inicializou os modelos com pesos ImageNet. As 30 épocas da E1 correspondem a treinos próprios. As métricas da época 30 da E2 e da E3 vêm de checkpoints intermediários de treinos planejados para 60 épocas. [Relatório da E2](inception_v3_60epochs.md) · [Relatório da E3](inception_v3_transfer_learning.md)

Questões abertas para novos experimentos incluem:

- Avaliação em um conjunto externo.
- Repetição dos experimentos com diferentes sementes.
- Investigação da origem das estatísticas inadequadas
  da Batch Normalization.

## 10. Referência

Lima et al. (2025). *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*. [Artigo](https://doi.org/10.22456/2175-2745.143545)

## 11. Arquivos experimentais

[Resultados, configurações e gráficos](../../results/inception_v3/30_epochs/)

Os pesos e checkpoints permanecem armazenados no Google Drive.
