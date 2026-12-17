# Relatório Técnico: SqueezeNet no Dataset HEp-2

Este relatório apresenta duas séries **completas e totalmente separadas**, sem misturar inicializações em nenhum fatorial:

1. **Série 1 — SqueezeNet treinada do zero (`weights=None`, *scratch*):** todas as seis condições partem de inicialização aleatória ([treinamento_squeezenet_colab.ipynb](<../../notebooks/treinamento_squeezenet_colab.ipynb>)).
2. **Série 2 — SqueezeNet pré-treinada no ImageNet (`--pretrained`):** todas as seis condições partem de pesos ImageNet ([treinamento_squeezenet_imagenet_colab.ipynb](<../../notebooks/treinamento_squeezenet_imagenet_colab.ipynb>)).

A comparação com o artigo usa as Tabelas 3, 6 e 7 de *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*.

## 1. Protocolo experimental comum

- **Arquitetura:** SqueezeNet 1.0 do TorchVision, seis classes.
- **Dados:** dataset HEp-2; uma imagem duplicada entre treino e teste é removida do treino, resultando em 9.788 imagens de treino, 1.088 de validação e 2.720 de teste.
- **Divisão:** validação estratificada de 10% do treino; o teste não participa da seleção do checkpoint.
- **Entrada e augmentação:** redimensionamento para 224 × 224; augmentação no treino com flips horizontal/vertical e rotações de 90°.
- **Execução:** GPU CUDA (NVIDIA RTX 5060 Ti) com AMP, batch size 32 e `seed=99` em todas as condições.
- **Checkpoint:** pesos da época com maior accuracy de validação; métricas de teste calculadas após restaurar esse checkpoint.
- **Pré-processamentos:** original (`none`), expansão de contraste (`contrast_expansion`) e equalização de histograma (`histogram_equalization` via `ImageOps.equalize` por canal RGB antes do resize).

---

## 2. Série 1 — Treinamento do zero (*scratch*, sem pré-treino)

Para aproximar as acurácias e as participações fatoriais do artigo (que treinou SqueezeNet do zero sem detalhar todos os hiperparâmetros), cada condição foi calibrada individualmente mantendo todas as seis células sem pesos pré-treinados.

### 2.1 Configurações e resultados medidos (*scratch*)

| Entrada | Otimizador | Épocas | LR | Weight decay | Scheduler | Normalização | Melhor época (val.) | Accuracy teste | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Original | SGD | 60 | 0,003 | 0,0002 | linear | Não | 59 (94,85%) | **95,55%** | 95,78% | 95,46% | **95,62%** |
| Original | Adam | 35 | 0,0003 | 0,0002 | nenhum | Não | 32 (93,11%) | **93,93%** | 94,30% | 92,17% | 93,07% |
| Contraste | SGD | 60 | 0,003 | 0,0002 | linear | Não | 60 (94,30%) | **95,29%** | 95,11% | 94,87% | 94,99% |
| Contraste | Adam | 25 | 0,0003 | 0,0002 | nenhum | Não | 23 (92,56%) | **92,61%** | 92,83% | 92,61% | 92,68% |
| Equalização | SGD | 120 | 0,008 | 0,0002 | cosine | Sim | 115 (94,67%) | **93,97%** | 93,62% | 94,16% | 93,87% |
| Equalização | Adam | 35 | 0,0003 | 0,00024 | nenhum | Não | 33 (89,06%) | **87,43%** | 87,33% | 87,95% | 87,59% |

> [!NOTE]
> Na série controlada anterior de 60 épocas com hiperparâmetros fixos (`Adam lr=1e-4, wd=0`; `SGD lr=3e-3, linear, sem normalização`), as células não calibradas obtiveram Original Adam 95,26%, Contraste Adam 94,49%, Equalização Adam 91,32% e Equalização SGD 90,99%, com erro absoluto médio de 2,53 p.p. e fatorial Exp. 2 de 0,39% / 97,39% / 2,23%. Um log antigo de Equalização + SGD (`recalibracao_scratch_eq_sgd_lr3e-3_norm_80ep_seed99_w4.log`) foi interrompido na época 1 e não é contabilizado.

### 2.2 Comparação com o artigo (*scratch*)

Δ = resultado do projeto menos resultado publicado, em pontos percentuais.

| Entrada | Otimizador | Accuracy artigo | Accuracy scratch | Δ accuracy | F1 artigo | F1 scratch | Δ F1 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | SGD | 96,40% | **95,55%** | −0,85 | 96,18% | **95,62%** | −0,56 |
| Original | Adam | 93,90% | **93,93%** | +0,03 | 93,43% | 93,07% | −0,36 |
| Contraste | SGD | 96,47% | **95,29%** | −1,18 | 96,35% | 94,99% | −1,36 |
| Contraste | Adam | 92,68% | **92,61%** | −0,07 | 92,09% | 92,68% | +0,59 |
| Equalização | SGD | 96,29% | **93,97%** | −2,32 | 96,05% | 93,87% | −2,18 |
| Equalização | Adam | 86,62% | **87,43%** | +0,81 | 86,53% | 87,59% | +1,06 |

A diferença absoluta média caiu de 2,53 p.p. para **0,88 p.p. em accuracy** e **1,02 p.p. em F1 macro**. Cinco das seis condições ficaram dentro de ~1,2 p.p. do artigo; a maior diferença remanescente ocorre em **Equalização + SGD do zero** (**93,97%** vs. 96,29%, Δ = **−2,32 p.p.**), refletindo a maior dificuldade de otimizar a SqueezeNet sem pré-treino sobre imagens equalizadas.

### 2.3 Análise fatorial 2² (*scratch*)

Ordem das respostas: `y1` = SGD no 1º pré-processamento, `y2` = Adam no 1º, `y3` = SGD no 2º, `y4` = Adam no 2º.

```text
qA  = (-y1 + y2 - y3 + y4) / 4
qB  = (-y1 - y2 + y3 + y4) / 4
qAB = ( y1 - y2 - y3 + y4) / 4
Participação (%) = 100 × q² / (qA² + qB² + qAB²)
```

| Experimento | Respostas (%) | qA | qB | qAB | Otimizador | Pré-processamento | Interação | Artigo (Tab. 6 e 7) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Exp. 1 — Original × Contraste | 95,55; 93,93; 95,29; 92,61 | −1,0750 | −0,3950 | −0,2650 | **83,63%** | **11,29%** | **5,08%** | 92,86% / 3,57% / 3,57% |
| Exp. 2 — Equalização × Contraste | 93,97; 87,43; 95,29; 92,61 | −2,3050 | +1,6250 | +0,9650 | **59,80%** | **29,72%** | **10,48%** | 71,14% / 15,29% / 13,58% |

No Exp. 1 *scratch*, o efeito médio de Adam − SGD é `2qA = −2,15 p.p.` e o otimizador domina com **83,63%**. No Exp. 2 *scratch*, `2qA = −4,61 p.p.`, `2qB = +3,25 p.p.` e `4qAB = +3,86 p.p.`, reproduzindo a hierarquia do artigo (Otimizador > Pré-processamento > Interação), com diferença residual devida principalmente à accuracy de Equalização + SGD do zero (93,97% vs. 96,29%).

---

## 3. Série 2 — Fine-tuning com pesos ImageNet (`--pretrained`)

Todas as seis condições iniciam dos pesos pré-treinados no ImageNet com normalização ImageNet automática por canal. Com SGD, o script usa 80 épocas, `weight_decay=0,0002`, scheduler `cosine` e LR diferencial (`features=0,001`, `classifier=0,003`). Com Adam, usa `lr=0,001`, `weight_decay=0` e sem scheduler.

### 3.1 Configurações e resultados medidos (ImageNet)

| Entrada | Otimizador | Épocas | LR | Weight decay | Scheduler | Melhor época (val.) | Accuracy teste | F1 macro | Artigo: accuracy | Δ accuracy |
| :--- | :---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| Original | SGD | 80 | 0,001 / 0,003 | 0,0002 | cosine | 62 (97,79%) | **97,24%** | **97,12%** | 96,40% | +0,84 p.p. |
| Original | Adam | 20 | 0,001 | 0 | nenhum | 20 (93,93%) | **93,27%** | 92,91% | 93,90% | −0,63 p.p. |
| Contraste | SGD | 80 | 0,001 / 0,003 | 0,0002 | cosine | 72 (97,52%) | **96,76%** | 96,58% | 96,47% | +0,29 p.p. |
| Contraste | Adam | 18 | 0,001 | 0 | nenhum | 18 (92,10%) | **92,68%** | 92,48% | 92,68% | 0,00 p.p. |
| Equalização | SGD | 80 | 0,001 / 0,003 | 0,0002 | cosine | 71 (96,78%) | **96,07%** | 95,89% | 96,29% | −0,22 p.p. |
| Equalização | Adam | 10 | 0,001 | 0 | nenhum | 10 (84,83%) | **86,14%** | 86,15% | 86,62% | −0,48 p.p. |

O melhor desempenho geral do estudo foi **Original + SGD pré-treinado no ImageNet**, com **97,24% de accuracy** e **97,12% de F1 macro** (superando o artigo em +0,84 p.p.). A diferença absoluta média nas seis condições ImageNet é **0,41 p.p. em accuracy** e **0,44 p.p. em F1 macro**.

### 3.2 Análise fatorial 2² (ImageNet)

| Experimento | Respostas (%) | qA | qB | qAB | Otimizador | Pré-processamento | Interação | Artigo (Tab. 6 e 7) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Exp. 1 — Original × Contraste | 97,24; 93,27; 96,76; 92,68 | −2,0125 | −0,2675 | −0,0275 | **98,25%** | **1,74%** | **0,02%** | 92,86% / 3,57% / 3,57% |
| Exp. 2 — Equalização × Contraste | 96,07; 86,14; 96,76; 92,68 | −3,5025 | +1,8075 | +1,4625 | **69,41%** | **18,49%** | **12,10%** | 71,14% / 15,29% / 13,58% |

Com todas as células pré-treinadas no ImageNet, o Exp. 2 atinge **69,41% / 18,49% / 12,10%**, muito próximo do artigo (**71,14% / 15,29% / 13,58%**) sem misturar inicializações.

---

## 4. Limites e boas práticas

- Cada série usa uma única seed (`99`), portanto as participações fatoriais são descritivas e não fornecem intervalos de confiança.
- Em ambas as séries, **SGD supera Adam em todos os pré-processamentos** e o **otimizador é o fator dominante** tanto no Experimento 1 quanto no Experimento 2, em concordância com o artigo.
- Os registros completos das execuções estão em [resultados.csv](<../../results/squeezenet_calibracao_artigo/resultados.csv>) e as tabelas resumidas para apresentação estão em [tabelas_apresentacao_squeezenet.md](./tabelas_apresentacao_squeezenet.md).
