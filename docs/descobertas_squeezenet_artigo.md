# Relatório Técnico: SqueezeNet no Dataset HEp-2

Este relatório apresenta a série controlada registrada em [treinamento_squeezenet_colab(1).ipynb](<../treinamento_squeezenet_colab(1).ipynb>) e compara seus resultados com a Tabela 3 do artigo *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*.

Os resultados anteriores do projeto — entre eles Adam + Equalização com seed 32 — pertencem a uma série exploratória com configurações diferentes. Eles foram substituídos aqui pela nova série pareada e não devem ser combinados com ela.

## 1. Protocolo experimental

- **Arquitetura:** SqueezeNet 1.0 do TorchVision, inicialização aleatória (`weights=None`), seis classes.
- **Dados:** dataset HEp-2; uma imagem duplicada entre treino e teste é removida do treino. O protocolo resultou em 9.788 imagens de treino, 1.088 de validação e 2.720 de teste.
- **Divisão:** validação estratificada de 10% do treino; o teste não participa da seleção do checkpoint.
- **Treinamento:** 60 épocas, batch size 32, redimensionamento para 224 × 224 e augmentação no treino com flips horizontal/vertical e rotações de 90°.
- **Entrada:** sem normalização por canal (`Normalize: False`).
- **Execução:** GPU CUDA com AMP; seed 99 em todas as seis condições.
- **Checkpoint:** pesos da época com maior accuracy de validação; métricas de teste calculadas após restaurar esse checkpoint.

Os parâmetros permanecem constantes entre os três pré-processamentos dentro de cada otimizador:

| Otimizador | LR | Weight decay | Scheduler |
| :--- | ---: | ---: | :--- |
| Adam | 0,0001 | 0 | Nenhum |
| SGD | 0,003 | 0,0002 | Decaimento linear até zero (`LambdaLR`) |

O contraste usa o aumento de contraste implementado no projeto. A equalização aplica `ImageOps.equalize` separadamente aos canais RGB antes do resize.

## 2. Resultados da série controlada

Precision, recall e F1 são médias macro. O melhor valor de validação foi usado somente para escolher o checkpoint.

| Entrada | Otimizador | Melhor época (accuracy val.) | Accuracy teste | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 53 (95,96%) | **95,26%** | 94,72% | 95,29% | 94,98% |
| Original | SGD | 59 (94,85%) | **95,55%** | 95,78% | 95,46% | **95,62%** |
| Expansão de contraste | Adam | 55 (94,49%) | **94,49%** | 94,59% | 93,47% | 93,94% |
| Expansão de contraste | SGD | 60 (94,30%) | **95,29%** | 95,11% | 94,87% | 94,99% |
| Equalização | Adam | 57 (92,83%) | **91,32%** | **91,75%** | **91,14%** | **91,37%** |
| Equalização | SGD | 58 (92,92%) | **90,99%** | 91,23% | 90,33% | 90,70% |

O melhor resultado de teste foi Original + SGD, com **95,55% de accuracy** e **95,62% de F1 macro**. Na equalização, Adam superou SGD em **0,33 p.p.** de accuracy nesta seed.

## 3. Comparação com o artigo

Δ = resultado do projeto menos resultado publicado, em pontos percentuais. O artigo reporta as métricas abaixo para SqueezeNet 1.0.

| Entrada | Otimizador | Accuracy artigo | Accuracy projeto | Δ accuracy | F1 artigo | F1 projeto | Δ F1 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 93,90% | **95,26%** | +1,36 | 93,43% | **94,98%** | +1,55 |
| Original | SGD | 96,40% | **95,55%** | -0,85 | 96,18% | **95,62%** | -0,56 |
| Expansão de contraste | Adam | 92,68% | **94,49%** | +1,81 | 92,09% | **93,94%** | +1,85 |
| Expansão de contraste | SGD | 96,47% | **95,29%** | -1,18 | 96,35% | **94,99%** | -1,36 |
| Equalização | Adam | 86,62% | **91,32%** | +4,70 | 86,53% | **91,37%** | +4,84 |
| Equalização | SGD | 96,29% | **90,99%** | -5,30 | 96,05% | **90,70%** | -5,35 |

A diferença absoluta média nas seis condições é **2,53 p.p. em accuracy** e **2,59 p.p. em F1 macro**. O artigo não informa todos os hiperparâmetros, a divisão exata dos dados, as seeds ou detalhes suficientes da equalização. Portanto, os valores servem como comparação, mas não demonstram reprodução exata do experimento publicado.

## 4. Análise fatorial 2²

Cada resposta `y` é a accuracy de teste em porcentagem. A ordem é SGD no primeiro pré-processamento, Adam no primeiro, SGD no segundo e Adam no segundo. Os coeficientes são:

```text
qA  = (-y1 + y2 - y3 + y4) / 4
qB  = (-y1 - y2 + y3 + y4) / 4
qAB = ( y1 - y2 - y3 + y4) / 4
Contribuição (%) = 100 × q² / (qA² + qB² + qAB²)
```

### Experimento 1 — Original × Contraste

| y1 — SGD/Original | y2 — Adam/Original | y3 — SGD/Contraste | y4 — Adam/Contraste |
| ---: | ---: | ---: | ---: |
| 95,55% | 95,26% | 95,29% | 94,49% |

| Coeficiente | Valor (p.p.) |
| :--- | ---: |
| qA | -0,2725 |
| qB | -0,2575 |
| qAB | -0,1275 |

Contribuições do projeto: **otimizador 47,35%**, **pré-processamento 42,28%**, **interação 10,37%**. O artigo, Tabela 6, reporta **92,86% / 3,57% / 3,57%**.

### Experimento 2 — Equalização × Contraste

| y1 — SGD/Equalização | y2 — Adam/Equalização | y3 — SGD/Contraste | y4 — Adam/Contraste |
| ---: | ---: | ---: | ---: |
| 90,99% | 91,32% | 95,29% | 94,49% |

| Coeficiente | Valor (p.p.) |
| :--- | ---: |
| qA | -0,1175 |
| qB | +1,8675 |
| qAB | -0,2825 |

Contribuições do projeto: **otimizador 0,39%**, **pré-processamento 97,39%**, **interação 2,23%**. O artigo, Tabela 7, reporta **71,14% / 15,29% / 13,58%**.

No Experimento 2, os efeitos brutos médios são `2qA = −0,24 p.p.` para Adam − SGD, `2qB = +3,74 p.p.` para contraste − equalização, e `4qAB = −1,13 p.p.` para a interação. A contribuição de B domina porque contraste supera equalização por cerca de 3,74 p.p. em média, enquanto a diferença média entre otimizadores é pequena. A contribuição percentual representa uma participação na soma dos quadrados, não uma variação de accuracy nessa mesma escala.

## 5. Interpretação e limites

- As seis células usam a mesma seed, split, arquitetura, épocas, batch size, augmentação, AMP e política de avaliação. Cada otimizador mantém LR e weight decay fixos entre original, contraste e equalização.
- A série tem uma seed; as contribuições são descritivas e não fornecem intervalo de confiança nem significância estatística. Repetições pareadas com várias seeds permitiriam estimar a variabilidade.
- A diferença em relação às contribuições do artigo persiste mesmo com o desenho interno controlado. Isso pode decorrer das diferenças de dados, pré-processamento e protocolo, que o artigo não detalha o suficiente para reprodução exata.
- Os resultados antigos do projeto foram obtidos com configurações diferentes, incluindo uma seed específica para Adam + equalização. Eles não devem ser misturados com esta série.

As métricas para apresentação estão em [tabelas_apresentacao_squeezenet.md](./tabelas_apresentacao_squeezenet.md).
