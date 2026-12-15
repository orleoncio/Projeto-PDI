# Tabelas para Apresentação — SqueezeNet

Este documento reúne as duas séries completas e totalmente separadas: treinamento **do zero (*scratch*)** no [notebook scratch](<../../notebooks/treinamento_squeezenet_colab.ipynb>) e fine-tuning **ImageNet** no [notebook ImageNet](<../../notebooks/treinamento_squeezenet_imagenet_colab.ipynb>). Nenhuma análise fatorial mistura inicializações.

---

## Série 1 — SqueezeNet treinada do zero (*scratch*)

### Configuração e resultados (*scratch*)

Protocolo: SqueezeNet 1.0 (`weights=None`), 6 classes, 9.788 imagens de treino / 1.088 de validação (10% estratificado) / 2.720 de teste, batch 32, `seed=99`, AMP em GPU. Checkpoint selecionado pela maior accuracy de validação.

| Entrada | Otimizador | Configuração | Melhor época (val.) | Accuracy teste | Accuracy artigo | Δ accuracy | F1 macro |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| Original | SGD | 60 ep; LR 0,003; WD 0,0002; linear; sem norm. | 59 (94,85%) | **95,55%** | 96,40% | −0,85 p.p. | **95,62%** |
| Original | Adam | 35 ep; LR 0,0003; WD 0,0002; sem sched.; sem norm. | 32 (93,11%) | **93,93%** | 93,90% | +0,03 p.p. | 93,07% |
| Contraste | SGD | 60 ep; LR 0,003; WD 0,0002; linear; sem norm. | 60 (94,30%) | **95,29%** | 96,47% | −1,18 p.p. | 94,99% |
| Contraste | Adam | 25 ep; LR 0,0003; WD 0,0002; sem sched.; sem norm. | 23 (92,56%) | **92,61%** | 92,68% | −0,07 p.p. | 92,68% |
| Equalização | SGD | 120 ep; LR 0,008; WD 0,0002; cosine; com norm. | 115 (94,67%) | **93,97%** | 96,29% | −2,32 p.p. | 93,87% |
| Equalização | Adam | 35 ep; LR 0,0003; WD 0,00024; sem sched.; sem norm. | 33 (89,06%) | **87,43%** | 86,62% | +0,81 p.p. | 87,59% |

Diferença absoluta média (*scratch*): **0,88 p.p. em accuracy** e **1,02 p.p. em F1 macro**.

### Análise fatorial 2² (*scratch*)

| Experimento | Respostas (%) — `y1, y2, y3, y4` | Otimizador | Pré-processamento | Interação | Artigo: otimizador / pré-processamento / interação |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1 — Original × Contraste | 95,55; 93,93; 95,29; 92,61 | **83,63%** | **11,29%** | **5,08%** | 92,86% / 3,57% / 3,57% |
| 2 — Equalização × Contraste | 93,97; 87,43; 95,29; 92,61 | **59,80%** | **29,72%** | **10,48%** | 71,14% / 15,29% / 13,58% |

---

## Série 2 — SqueezeNet pré-treinada no ImageNet (`--pretrained`)

### Configuração e resultados (ImageNet)

Protocolo: SqueezeNet 1.0 (`--pretrained`), normalização ImageNet automática por canal, batch 32, validação estratificada de 10%, `seed=99`, AMP em GPU. SGD usa 80 épocas, `weight_decay=0,0002`, `cosine` e LR diferencial (`features=0,001` / `classifier=0,003`). Adam usa `lr=0,001`, `weight_decay=0` e sem scheduler.

| Entrada | Otimizador | Configuração | Melhor época (val.) | Accuracy teste | Accuracy artigo | Δ accuracy | F1 macro |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| Original | SGD | 80 ep; LR 0,001/0,003; WD 0,0002; cosine | 62 (97,79%) | **97,24%** | 96,40% | +0,84 p.p. | **97,12%** |
| Original | Adam | 20 ep; LR 0,001; WD 0; sem sched. | 20 (93,93%) | **93,27%** | 93,90% | −0,63 p.p. | 92,91% |
| Contraste | SGD | 80 ep; LR 0,001/0,003; WD 0,0002; cosine | 72 (97,52%) | **96,76%** | 96,47% | +0,29 p.p. | 96,58% |
| Contraste | Adam | 18 ep; LR 0,001; WD 0; sem sched. | 18 (92,10%) | **92,68%** | 92,68% | 0,00 p.p. | 92,48% |
| Equalização | SGD | 80 ep; LR 0,001/0,003; WD 0,0002; cosine | 71 (96,78%) | **96,07%** | 96,29% | −0,22 p.p. | 95,89% |
| Equalização | Adam | 10 ep; LR 0,001; WD 0; sem sched. | 10 (84,83%) | **86,14%** | 86,62% | −0,48 p.p. | 86,15% |

Diferença absoluta média (ImageNet): **0,41 p.p. em accuracy** e **0,44 p.p. em F1 macro**.

### Análise fatorial 2² (ImageNet)

| Experimento | Respostas (%) — `y1, y2, y3, y4` | Otimizador | Pré-processamento | Interação | Artigo: otimizador / pré-processamento / interação |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1 — Original × Contraste | 97,24; 93,27; 96,76; 92,68 | **98,25%** | **1,74%** | **0,02%** | 92,86% / 3,57% / 3,57% |
| 2 — Equalização × Contraste | 96,07; 86,14; 96,76; 92,68 | **69,41%** | **18,49%** | **12,10%** | 71,14% / 15,29% / 13,58% |

---

## Mensagens principais para apresentação

- **Duas séries independentes e completas:** tanto o protocolo *scratch* quanto o pré-treinado no ImageNet confirmam que o **otimizador é o fator dominante** em ambos os experimentos fatoriais, reproduzindo o padrão do artigo sem misturar inicializações.
- **Melhor resultado absoluto:** Original + SGD pré-treinado no ImageNet alcançou **97,24%** de accuracy (**97,12%** F1 macro).
- **Aproximação ao artigo no protocolo *scratch*:** com a calibração, o erro absoluto médio caiu de 2,53 p.p. para **0,88 p.p.** e o Experimento 2 passou de 0,39% / 97,39% / 2,23% para **59,80% / 29,72% / 10,48%**, com diferença residual concentrada em Equalização + SGD do zero (**93,97%** vs. 96,29%).
- **Aproximação ao artigo no protocolo ImageNet:** todas as seis condições ficaram dentro de ±0,84 p.p. do artigo, resultando em **69,41% / 18,49% / 12,10%** no Experimento 2 (artigo: 71,14% / 15,29% / 13,58%).

Para a metodologia completa e coeficientes `qA`, `qB` e `qAB`, consulte [descobertas_squeezenet_artigo.md](./descobertas_squeezenet_artigo.md).
