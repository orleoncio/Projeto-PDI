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
| Equalização | SGD | 96,29% | **91,32%** | -4,97 | 96,05% | **91,11%** | -4,94 |

¹ A rodada final de Equalização + Adam usou `lr=0,0001` e `weight_decay=0`; as outras rodadas de Adam usaram `lr=0,001` e `weight_decay=0,0002`. Portanto, a comparação não mantém todos os hiperparâmetros constantes.

## Métricas completas do projeto

| Entrada | Otimizador | Accuracy | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Original | Adam | 93,68% | 93,83% | 92,40% | 93,03% |
| Original | SGD | **95,92%** | 95,70% | **95,32%** | **95,49%** |
| Expansão de contraste | Adam | 92,57% | 92,75% | 92,21% | 92,46% |
| Expansão de contraste | SGD | 95,00% | **95,16%** | 94,66% | 94,88% |
| Equalização | Adam (`lr=0,0001`) | 90,00% | 90,54% | 89,93% | 90,14% |
| Equalização | SGD | 91,32% | 91,22% | 91,21% | 91,11% |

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
- **Comparação com o artigo:** original e contraste ficaram próximos em várias métricas; equalização + SGD teve a maior diferença negativa entre as seis configurações.
- A SqueezeNet foi treinada do zero, e a validação foi usada para escolher o checkpoint. O teste não foi usado nessa seleção.

> **Nota:** estes resultados são da SqueezeNet 1.0 e das rodadas do notebook atual. O documento histórico `resultados_squeezenet.md` descreve checkpoints anteriores da SqueezeNet 1.1; não combine as tabelas sem identificar a versão e a configuração.

Para a análise técnica completa, consulte [descobertas_squeezenet_artigo.md](./descobertas_squeezenet_artigo.md).
