# Relatório Técnico: Treinamento da SqueezeNet no Dataset HEp-2

Este relatório resume as rodadas de treinamento da SqueezeNet e compara seus resultados com a Tabela 3 do artigo *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*.


## 1. Protocolo experimental

- **Arquitetura:** SqueezeNet 1.0 do TorchVision, `weights=None`, seis classes.
- **Dados:** HEp-2; uma imagem duplicada entre treino e teste é excluída do treino. Após a exclusão, são usadas 9.788 imagens para treino, 1.088 para validação e 2.720 para teste.
- **Divisão:** validação estratificada de 10% do conjunto de treino; o conjunto de teste fica separado da seleção do checkpoint.
- **Treinamento:** 60 épocas, batch size 32, aumento de dados por flips e rotações de 90 graus, redimensionamento para 224 × 224 e sem normalização por canais.
- **Checkpoint:** o modelo com melhor acurácia de validação é restaurado antes da avaliação final no teste.
- **Métricas:** accuracy e médias macro de precision, recall e F1.

As configurações finais são as registradas no [notebook de treinamento](../treinamento_squeezenet_colab.ipynb). As seis rodadas principais e a repetição de Equalização + SGD usam AMP. A rodada final Equalização + Adam tem taxa de aprendizado, weight decay e seed diferentes das outras execuções de Adam.

## 2. Resultados das seis rodadas finais

| Entrada | Otimizador | LR | Weight decay | Seed | Melhor época (val.) | Accuracy teste | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 0,001 | 0,0002 | 99 | 55 (93,47%) | **93,68%** | **93,83%** | 92,40% | 93,03% |
| Original | SGD | 0,003 | 0,0002 | 99 | 60 (95,04%) | **95,92%** | 95,70% | **95,32%** | **95,49%** |
| Expansão de contraste | Adam | 0,001 | 0,0002 | 99 | 58 (92,37%) | **92,57%** | 92,75% | 92,21% | **92,46%** |
| Expansão de contraste | SGD | 0,003 | 0,0002 | 99 | 55 (94,76%) | **95,00%** | **95,16%** | **94,66%** | **94,88%** |
| Equalização | Adam | 0,0001 | 0 | 32 | 39 (90,90%) | **90,00%** | **90,54%** | **89,93%** | **90,14%** |
| Equalização | SGD | 0,003 | 0,0002 | 99 | 60 (93,11%) | **91,32%** | **91,22%** | **91,21%** | **91,11%** |

O melhor resultado geral foi **Original + SGD**, com 95,92% de accuracy e 95,49% de F1 macro. Na rodada mais recente de equalização, Adam atingiu 90,00% de accuracy e 90,14% de F1; SGD atingiu 91,32% e 91,11%.

## 3. Histórico detalhado das rodadas

Os registros abaixo resumem os marcos dos logs do notebook; a acurácia de validação, e não a do teste, determina o checkpoint restaurado.

### Experimento A — Original + Adam

- **Configuração:** SqueezeNet 1.0 do zero; Adam (`lr=0,001`, `weight_decay=0,0002`); seed 99; AMP; 60 épocas.
- **Checkpoint:** `squeezenet10_original_adam_lr0.001_wd0.0002_val0.1_ep60_bs32_seed99.pth`.
- **Evolução:** época 1, loss 1,3278 / treino 45,15% / validação 53,12%; época 20, loss 0,3319 / validação 90,07%; época 55, loss 0,2026 / validação 93,47% (melhor); época 60, loss 0,1906 / validação 93,38%.
- **Teste:** accuracy 93,68%; precision 93,83%; recall 92,40%; F1 macro 93,03%.

### Experimento B — Original + SGD

- **Configuração:** SGD (`lr=0,003`, momentum 0,9, `weight_decay=0,0002`); seed 99; AMP; 60 épocas.
- **Checkpoint:** `squeezenet10_original_sgd_lr0.003_wd0.0002_val0.1_ep60_bs32_seed99.pth`.
- **Evolução:** época 1, loss 1,4942 / treino 34,99% / validação 38,97%; época 20, loss 0,3114 / validação 91,08%; época 40, loss 0,1843 / validação 93,57%; época 60, loss 0,1159 / treino 96,32% / validação 95,04% (melhor).
- **Teste:** accuracy 95,92%; precision 95,70%; recall 95,32%; F1 macro 95,49%.

### Experimento C — Expansão de contraste + Adam

- **Configuração:** Adam (`lr=0,001`, `weight_decay=0,0002`); seed 99; AMP; 60 épocas.
- **Checkpoint:** `squeezenet10_contrast_expansion_adam_lr0.001_wd0.0002_val0.1_ep60_bs32_seed99.pth`.
- **Evolução:** época 1, loss 1,3458 / treino 43,47% / validação 53,77%; época 20, loss 0,3543 / validação 88,60%; época 58, loss 0,2272 / validação 92,37% (melhor); época 60, loss 0,2295 / validação 90,90%.
- **Teste:** accuracy 92,57%; precision 92,75%; recall 92,21%; F1 macro 92,46%.

### Experimento D — Expansão de contraste + SGD

- **Configuração:** SGD (`lr=0,003`, momentum 0,9, `weight_decay=0,0002`); seed 99; AMP; 60 épocas.
- **Checkpoint:** `squeezenet10_contrast_expansion_sgd_lr0.003_wd0.0002_val0.1_ep60_bs32_seed99.pth`.
- **Evolução:** época 1, loss 1,4662 / treino 37,08% / validação 49,17%; época 20, loss 0,3033 / validação 88,97%; época 55, loss 0,1410 / validação 94,76% (melhor); época 60, loss 0,1282 / validação 94,49%.
- **Teste:** accuracy 95,00%; precision 95,16%; recall 94,66%; F1 macro 94,88%.

### Experimento E — Equalização + Adam

- **Configuração:** Adam (`lr=0,0001`, `weight_decay=0`); seed 32; AMP; 60 épocas. Esta configuração foi escolhida depois de tentativas iniciais de Adam com taxa maior que ficaram próximas de 20% de acurácia.
- **Checkpoint:** `squeezenet10_histogram_equalization_adam_lr0.0001_wd0_val0.1_ep60_bs32_seed32.pth`.
- **Evolução:** época 1, loss 1,5835 / treino 32,14% / validação 37,13%; época 10, loss 0,6291 / validação 80,06%; época 30, loss 0,3489 / validação 86,76%; época 39, loss 0,3015 / treino 89,03% / validação 90,90% (melhor); época 60, loss 0,2328 / validação 89,98%.
- **Teste:** accuracy 90,00%; precision 90,54%; recall 89,93%; F1 macro 90,14%.

### Experimento F — Equalização + SGD (rodada mais recente, seed 99)

- **Configuração:** SGD (`lr=0,003`, momentum 0,9, `weight_decay=0,0002`); seed 99; AMP; 60 épocas.
- **Checkpoint:** `squeezenet10_histogram_equalization_sgd_lr0.003_wd0.0002_val0.1_ep60_bs32_seed99.pth`.
- **Evolução:** época 1, loss 1,7371 / treino 19,91% / validação 30,33%; época 20, loss 0,5038 / validação 84,65%; época 46, loss 0,2400 / validação 91,73%; época 56, loss 0,1953 / validação 92,74%; época 60, loss 0,1783 / treino 93,59% / validação 93,11% (melhor).
- **Teste:** accuracy 91,32%; precision 91,22%; recall 91,21%; F1 macro 91,11%.


## 4. Comparação com a Tabela 3 do artigo

As diferenças são calculadas como resultado do projeto menos o valor publicado, em pontos percentuais (p.p.). Os valores do artigo são para SqueezeNet 1.0, a mesma versão usada nestas rodadas.

| Entrada | Otimizador | Métrica | Artigo (%) | Projeto (%) | Δ (p.p.) |
| :--- | :---: | :--- | ---: | ---: | ---: |
| Original | Adam | Accuracy | 93,90 | **93,68** | -0,22 |
| Original | Adam | Precision / Recall / F1 macro | 93,47 / 93,45 / 93,43 | **93,83 / 92,40 / 93,03** | +0,36 / -1,05 / -0,40 |
| Original | SGD | Accuracy | 96,40 | **95,92** | -0,48 |
| Original | SGD | Precision / Recall / F1 macro | 96,82 / 95,66 / 96,18 | **95,70 / 95,32 / 95,49** | -1,12 / -0,34 / -0,69 |
| Expansão de contraste | Adam | Accuracy | 92,68 | **92,57** | -0,11 |
| Expansão de contraste | Adam | Precision / Recall / F1 macro | 92,75 / 91,65 / 92,09 | **92,75 / 92,21 / 92,46** | 0,00 / +0,56 / +0,37 |
| Expansão de contraste | SGD | Accuracy | 96,47 | **95,00** | -1,47 |
| Expansão de contraste | SGD | Precision / Recall / F1 macro | 96,39 / 96,33 / 96,35 | **95,16 / 94,66 / 94,88** | -1,23 / -1,67 / -1,47 |
| Equalização | Adam | Accuracy | 86,62 | **90,00** | +3,38 |
| Equalização | Adam | Precision / Recall / F1 macro | 87,79 / 86,48 / 86,53 | **90,54 / 89,93 / 90,14** | +2,75 / +3,45 / +3,61 |
| Equalização | SGD | Accuracy | 96,29 | **91,32** | -4,97 |
| Equalização | SGD | Precision / Recall / F1 macro | 96,37 / 95,78 / 96,05 | **91,22 / 91,21 / 91,11** | -5,15 / -4,57 / -4,94 |

A diferença absoluta média nas seis combinações principais foi **1,77 p.p. em accuracy** e **1,91 p.p. em F1 macro**. A comparação com o artigo é **meramente especulativa**: embora o artigo apresente os fatores, as métricas e os resultados, ele não descreve suficientemente como cada treino foi realizado nem informa os hiperparâmetros completos (por exemplo, learning rate, weight decay, batch size, seeds e política de épocas/checkpoint). Assim, não é possível reproduzir exatamente o protocolo publicado ou atribuir as diferenças somente à arquitetura, ao otimizador ou ao pré-processamento.



## 5. Decomposição fatorial 2²

O artigo apresenta dois experimentos fatoriais 2²: (1) otimizador (SGD/Adam) × entrada (Original/Expansão de contraste) e (2) otimizador (SGD/Adam) × entrada (Equalização/Expansão de contraste). Para cada experimento, a ordem das quatro respostas é SGD no primeiro pré-processamento, Adam no primeiro, SGD no segundo e Adam no segundo. Os coeficientes e contribuições são:

```text
qA  = (-y1 + y2 - y3 + y4) / 4
qB  = (-y1 - y2 + y3 + y4) / 4
qAB = ( y1 - y2 - y3 + y4) / 4
Contribuição do fator = 100 × q² / (qA² + qB² + qAB²)
```

As respostas são a acurácia de teste em porcentagem. Os dados já treinados produzem:

| Experimento | y1 | y2 | y3 | y4 |
| :--- | :--- | :--- | :--- | :--- |
| 1 — Original × Contraste | SGD/Original: 95,92% | Adam/Original: 93,68% | SGD/Contraste: 95,00% | Adam/Contraste: 92,57% |
| 2 — Equalização × Contraste | SGD/Equalização: 91,32% (seed 99) | Adam/Equalização: 90,00% | SGD/Contraste: 95,00% | Adam/Contraste: 92,57% |

| Decomposição da acurácia | Otimizador | Pré-processamento | Interação |
| :--- | ---: | ---: | ---: |
| Experimento 1 — dados do projeto | **83,99%** | **15,87%** | **0,14%** |
| Experimento 1 — artigo, Tabela 6 | 92,86% | 3,57% | 3,57% |
| Experimento 2 — dados do projeto | **25,87%** | **71,86%** | **2,27%** |
| Experimento 2 — artigo, Tabela 7 | 71,14% | 15,29% | 13,58% |

A contribuição é uma proporção da soma dos quadrados dos coeficientes; não indica, por si só, se o efeito aumenta ou reduz a acurácia. Os coeficientes `qA`, `qB` e `qAB` do projeto (usando a rodada mais recente `seed=99`, `91,32%` em Equalização + SGD) são, respectivamente, `-1,1675`, `-0,5075` e `-0,0475` p.p. no Experimento 1; e **`-0,9375`**, **`+1,5625`** e **`-0,2775`** p.p. no Experimento 2. *(Nota: os valores `-0,8100`, `1,6900` e `-0,4050` correspondiam à rodada anterior `seed=40` com `90,81%`, que resulta em `17,85% / 77,69% / 4,46%`.)*



Para as métricas e tabelas desta série, use também [tabelas_apresentacao_squeezenet.md](./tabelas_apresentacao_squeezenet.md).
