# Tabelas para Apresentação — SqueezeNet

Resumo das rodadas atuais da SqueezeNet no dataset HEp-2, preparado para slides e apresentações.

## Configuração do experimento

| Item | Configuração |
| :--- | :--- |
| Arquitetura | SqueezeNet 1.0, treinada do zero (`weights=None`) |
| Classes | 6 |
| Treino / validação | 9.788 / 1.088 imagens; validação estratificada de 10% |
| Teste | 2.720 imagens |
| Épocas / batch size | 60 / 32 |
| Seleção do modelo | Melhor accuracy de validação |
| Métricas | Accuracy e médias macro de precision, recall e F1 |

## Resultados principais

Valores do artigo retirados da Tabela 3. Δ = projeto − artigo, em pontos percentuais.

| Entrada | Otimizador | Accuracy artigo | Accuracy projeto | Δ accuracy | F1 artigo | F1 projeto | Δ F1 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 93,90% | **93,68%** | -0,22 | 93,43% | **93,03%** | -0,40 |
| Original | SGD | 96,40% | **95,92%** | -0,48 | 96,18% | **95,49%** | -0,69 |
| Expansão de contraste | Adam | 92,68% | **92,57%** | -0,11 | 92,09% | **92,46%** | +0,37 |
| Expansão de contraste | SGD | 96,47% | **95,00%** | -1,47 | 96,35% | **94,88%** | -1,47 |
| Equalização | Adam¹ | 86,62% | **90,00%** | +3,38 | 86,53% | **90,14%** | +3,61 |
| Equalização | SGD¹ | 96,29% | **91,32%** | -4,97 | 96,05% | **91,11%** | -4,94 |

¹ Equalização + SGD: rodada mais recente com seed 99; a execução anterior (seed 40) obteve 90,81% de accuracy e 90,67% de F1 macro. A rodada de Equalização + Adam usou `lr=0,0001` e `weight_decay=0`; as outras rodadas de Adam usaram `lr=0,001` e `weight_decay=0,0002`. Portanto, nem todas as comparações mantêm todos os hiperparâmetros constantes.

## Métricas completas do projeto

| Entrada | Otimizador | Accuracy | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Original | Adam | 93,68% | 93,83% | 92,40% | 93,03% |
| Original | SGD | **95,92%** | 95,70% | **95,32%** | **95,49%** |
| Expansão de contraste | Adam | 92,57% | 92,75% | 92,21% | 92,46% |
| Expansão de contraste | SGD | 95,00% | **95,16%** | 94,66% | 94,88% |
| Equalização | Adam (`lr=0,0001`) | 90,00% | 90,54% | 89,93% | 90,14% |
| Equalização | SGD (seed 99) | 91,32% | 91,22% | 91,21% | 91,11% |

Execução anterior de Equalização + SGD (seed 40): accuracy 90,81%, precision macro 91,27%, recall macro 90,17% e F1 macro 90,67%. Os resultados são reportados por seed, sem escolher o melhor pelo teste.

## Análise fatorial 2² — exploratória

O artigo define dois cruzamentos: **Experimento 1:** SGD/Adam × Original/Contraste; **Experimento 2:** SGD/Adam × Equalização/Contraste. Aplicando as fórmulas das Tabelas 6 e 7 às acurácias de teste já registradas:

| Experimento | Contribuição do otimizador — projeto | Pré-processamento — projeto | Interação — projeto | Artigo: otimizador / pré-processamento / interação |
| :--- | ---: | ---: | ---: | :--- |
| 1 — Original × Contraste | **83,99%** | **15,87%** | **0,14%** | 92,86% / 3,57% / 3,57% |
| 2 — Equalização × Contraste | **25,87%** | **71,86%** | **2,27%** | 71,14% / 15,29% / 13,58% |

Respostas usadas (ordem: SGD no primeiro pré-processamento, Adam no primeiro, SGD no segundo, Adam no segundo): **Exp. 1:** 95,92%, 93,68%, 95,00%, 92,57%; **Exp. 2:** 91,32%, 90,00%, 95,00%, 92,57%. Usando a execução anterior de SGD + equalização (seed 40; 90,81%), o Exp. 2 resulta em **17,85% / 77,69% / 4,46%**.

> **Interpretação e correção aplicada:** o artigo não informa todos os hiperparâmetros usados (como learning rate, scheduler e normalização), e a rodada registrada acima quebrou o controle fatorial (`Equalização + Adam` usou `lr=0,0001`, `wd=0` e `seed=32`) além de sofrer subconvergência em `Equalização + SGD` (`lr=0,003` com decaimento linear até zero e sem normalização de entrada). O script `main_squeezenet.py` e o notebook `treinamento_squeezenet_colab.ipynb` foram corrigidos para usar `CosineAnnealingLR` com `SGD_LR=0,01`, `--normalize` e hiperparâmetros uniformes nos 6 cenários; reexecute o notebook em GPU para atualizar as tabelas com a nova série controlada.

## Rodadas de ajuste de Adam com equalização

| LR | Weight decay | Observação |
| ---: | ---: | :--- |
| 0,003 | 0,0002 | Platô próximo a 20,6% na validação; teste com 21,73% de accuracy e 5,95% de F1 macro |
| 0,001 | 0,0002 | O log disponível também mostrou accuracy de treino/validação próxima de 20%; sem métricas finais registradas |
| **0,0001** | **0** | A loss voltou a cair; melhor validação de 90,90%; teste com **90,00% accuracy e 90,14% F1 macro** |

Os resultados favorecem a hipótese de que uma taxa menor ajudou Adam a aprender com a equalização. Como também houve mudança de weight decay e seed na rodada final, isso não isola apenas o efeito do LR.

## Mensagens-chave para os slides

- **Melhor resultado geral:** imagem original + SGD — **95,92% de accuracy e 95,49% de F1 macro**.
- **Adam + equalização:** as tentativas iniciais ficaram perto de 20%; com `lr=0,0001`, a rodada final chegou a **90,00% de accuracy**.
- **Comparação com o artigo:** original e contraste ficaram próximos em várias métricas; equalização + SGD teve a maior diferença negativa entre as seis configurações. A comparação é especulativa porque o artigo não informa detalhes suficientes do treinamento e dos hiperparâmetros para reproduzi-lo exatamente.
- A SqueezeNet foi treinada do zero, e a validação foi usada para escolher o checkpoint. O teste não foi usado nessa seleção.


Para a análise técnica completa, consulte [descobertas_squeezenet_artigo.md](./descobertas_squeezenet_artigo.md).
