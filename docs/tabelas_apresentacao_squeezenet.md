# Tabelas para Apresentação — SqueezeNet

Resultados da série controlada registrada em [treinamento_squeezenet_colab(1).ipynb](<../treinamento_squeezenet_colab(1).ipynb>), comparados aos valores publicados para a SqueezeNet 1.0.

## Configuração experimental

| Item | Configuração |
| :--- | :--- |
| Arquitetura | SqueezeNet 1.0, do zero (`weights=None`) |
| Classes | 6 |
| Treino / validação | 9.788 / 1.088 imagens; split estratificado de 10% |
| Teste | 2.720 imagens |
| Épocas / batch size | 60 / 32 |
| Seed | 99 para as seis condições |
| Entrada | RGB, redimensionada para 224 × 224; sem normalização por canal |
| Augmentação | Flips horizontal/vertical e rotações de 90° no treino |
| Precisão | AMP em GPU |
| Seleção do checkpoint | Maior accuracy de validação; teste usado somente na avaliação final |

Os hiperparâmetros são constantes entre os três pré-processamentos dentro de cada otimizador. Adam usa `lr=0,0001`, `weight_decay=0` e sem scheduler. SGD usa `lr=0,003`, momentum `0,9`, `weight_decay=0,0002` e `LambdaLR` linear até zero.

## Resultados da série controlada

As métricas do projeto foram extraídas dos outputs do notebook. Precision, recall e F1 são médias macro.

| Entrada | Otimizador | Melhor época (val.) | Accuracy teste | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 53 (95,96%) | **95,26%** | 94,72% | 95,29% | **94,98%** |
| Original | SGD | 59 (94,85%) | **95,55%** | **95,78%** | **95,46%** | **95,62%** |
| Expansão de contraste | Adam | 55 (94,49%) | **94,49%** | 94,59% | 93,47% | 93,94% |
| Expansão de contraste | SGD | 60 (94,30%) | **95,29%** | 95,11% | 94,87% | 94,99% |
| Equalização | Adam | 57 (92,83%) | **91,32%** | 91,75% | **91,14%** | **91,37%** |
| Equalização | SGD | 58 (92,92%) | **90,99%** | 91,23% | 90,33% | 90,70% |

## Comparação com o artigo

Δ = projeto − artigo, em pontos percentuais. Os valores do artigo são da Tabela 3.

| Entrada | Otimizador | Accuracy artigo | Accuracy projeto | Δ accuracy | F1 artigo | F1 projeto | Δ F1 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 93,90% | **95,26%** | +1,36 | 93,43% | **94,98%** | +1,55 |
| Original | SGD | 96,40% | **95,55%** | -0,85 | 96,18% | **95,62%** | -0,56 |
| Expansão de contraste | Adam | 92,68% | **94,49%** | +1,81 | 92,09% | **93,94%** | +1,85 |
| Expansão de contraste | SGD | 96,47% | **95,29%** | -1,18 | 96,35% | **94,99%** | -1,36 |
| Equalização | Adam | 86,62% | **91,32%** | +4,70 | 86,53% | **91,37%** | +4,84 |
| Equalização | SGD | 96,29% | **90,99%** | -5,30 | 96,05% | **90,70%** | -5,35 |

A diferença absoluta média nas seis condições é **2,53 p.p. em accuracy** e **2,59 p.p. em F1 macro**. A comparação com o artigo é descritiva: o artigo não informa detalhes suficientes dos hiperparâmetros e do protocolo para garantir uma reprodução idêntica.

## Análise fatorial 2²

O Experimento 1 cruza otimizador (SGD/Adam) com entrada (Original/Contraste). O Experimento 2 cruza otimizador com entrada (Equalização/Contraste). A ordem das respostas é SGD no primeiro pré-processamento, Adam no primeiro, SGD no segundo e Adam no segundo.

| Experimento | Contribuição do otimizador | Pré-processamento | Interação | Artigo: otimizador / pré-processamento / interação |
| :--- | ---: | ---: | ---: | :--- |
| 1 — Original × Contraste | **47,35%** | **42,28%** | **10,37%** | 92,86% / 3,57% / 3,57% |
| 2 — Equalização × Contraste | **0,39%** | **97,39%** | **2,23%** | 71,14% / 15,29% / 13,58% |

Respostas usadas:

- **Experimento 1:** 95,55%, 95,26%, 95,29%, 94,49%.
- **Experimento 2:** 90,99%, 91,32%, 95,29%, 94,49%.

No Experimento 2, o efeito médio de Adam − SGD é **−0,24 p.p.**; contraste − equalização é **+3,74 p.p.**; a interação é **−1,13 p.p.**. Assim, nesta série, a accuracy média cai cerca de 3,74 p.p. com equalização em relação ao contraste, e a diferença média entre otimizadores é pequena. As contribuições são proporções da soma dos quadrados dos efeitos: não são variações de accuracy nessa mesma escala nem testes de significância.

## Mensagens principais

- **Maior accuracy:** Original + SGD, **95,55%**; F1 macro **95,62%**.
- **Equalização:** Adam obteve **91,32%** e SGD **90,99%** de accuracy, diferença de **0,33 p.p.** nesta seed.
- **Fatorial Equalização × Contraste:** o pré-processamento responde por **97,39%** da soma de quadrados dos efeitos calculados nesta série.
- A análise usa uma seed e deve ser interpretada como descritiva; seeds adicionais pareadas permitiriam estimar a variabilidade.

Para a descrição metodológica e os cálculos completos, consulte [descobertas_squeezenet_artigo.md](./descobertas_squeezenet_artigo.md).
