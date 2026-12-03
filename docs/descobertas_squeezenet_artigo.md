# Relatório Técnico: Treinamento da SqueezeNet no Dataset HEp-2

Este relatório resume as rodadas de treinamento da SqueezeNet e compara seus resultados com a Tabela 3 do artigo *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*.

> **Escopo:** os resultados abaixo são da SqueezeNet 1.0, treinada do zero, nas rodadas registradas no notebook atual. O documento histórico [resultados_squeezenet.md](./resultados_squeezenet.md) consolida checkpoints anteriores da SqueezeNet 1.1; não misture os dois conjuntos.

## 1. Protocolo experimental

- **Arquitetura:** SqueezeNet 1.0 do TorchVision, `weights=None`, seis classes.
- **Dados:** HEp-2; uma imagem duplicada entre treino e teste é excluída do treino. Após a exclusão, são usadas 9.788 imagens para treino, 1.088 para validação e 2.720 para teste.
- **Divisão:** validação estratificada de 10% do conjunto de treino; o conjunto de teste fica separado da seleção do checkpoint.
- **Treinamento:** 60 épocas, batch size 32, aumento de dados por flips e rotações de 90 graus, redimensionamento para 224 × 224 e sem normalização por canais.
- **Checkpoint:** o modelo com melhor acurácia de validação é restaurado antes da avaliação final no teste.
- **Métricas:** accuracy e médias macro de precision, recall e F1.

As configurações finais são as registradas no [notebook de treinamento](../treinamento_squeezenet_colab.ipynb). As quatro rodadas de imagem original/contraste e a rodada Equalização + SGD usam AMP; a rodada final Equalização + Adam também usa AMP, mas tem taxa de aprendizado, weight decay e seed diferentes.

## 2. Resultados das seis rodadas finais

| Entrada | Otimizador | LR | Weight decay | Seed | Melhor época (val.) | Accuracy teste | Precision macro | Recall macro | F1 macro |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Adam | 0,001 | 0,0002 | 99 | 55 (93,47%) | **93,68%** | **93,83%** | 92,40% | 93,03% |
| Original | SGD | 0,003 | 0,0002 | 99 | 60 (95,04%) | **95,92%** | 95,70% | **95,32%** | **95,49%** |
| Expansão de contraste | Adam | 0,001 | 0,0002 | 99 | 58 (92,37%) | **92,57%** | 92,75% | 92,21% | **92,46%** |
| Expansão de contraste | SGD | 0,003 | 0,0002 | 99 | 55 (94,76%) | **95,00%** | **95,16%** | **94,66%** | **94,88%** |
| Equalização | Adam | 0,0001 | 0 | 32 | 39 (90,90%) | **90,00%** | **90,54%** | **89,93%** | **90,14%** |
| Equalização | SGD | 0,003 | 0,0002 | 99 | 60 (93,11%) | **91,32%** | **91,22%** | **91,21%** | **91,11%** |

O melhor resultado geral foi **Original + SGD**, com 95,92% de accuracy e 95,49% de F1 macro. Entre as entradas com equalização, Adam atingiu 90,00% de accuracy e 90,14% de F1; SGD atingiu 91,32% e 91,11%, respectivamente.

## 3. Comparação com a Tabela 3 do artigo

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

A diferença absoluta média nas seis combinações foi **1,77 p.p. em accuracy** e **1,91 p.p. em F1 macro**. A comparação é contextual: o artigo e o projeto usam a mesma versão da arquitetura, mas nem todos os hiperparâmetros e procedimentos experimentais são idênticos.

## 4. Investigação de Adam com equalização

As tentativas iniciais de Adam + equalização ficaram próximas do desempenho de uma classe majoritária. Um dos logs completos, com `lr=0,003`, `weight_decay=0,0002`, seed 115 e AMP, permaneceu em cerca de 20,6% de accuracy de validação; no teste obteve 21,73% de accuracy e 5,95% de F1 macro. Uma tentativa com `lr=0,001` também mostrou o mesmo platô durante as épocas registradas.

| Rodada diagnóstica | LR | Weight decay | AMP | Resultado disponível |
| :--- | ---: | ---: | :---: | :--- |
| Adam + equalização, seed 115 | 0,003 | 0,0002 | Sim | Validação ~20,6%; teste: 21,73% accuracy e 5,95% F1 macro |
| Adam + equalização, seed 111 | 0,001 | 0,0002 | Sim | Log parcial até a época 25; accuracy de treino e validação em torno de 20% |
| Adam + equalização | 0,001 | 0 | Não | A execução foi relatada como ainda estagnada; o log disponível não inclui métricas finais |
| Adam + equalização, seed 32 | **0,0001** | **0** | Sim | Melhor validação: 90,90% na época 39; teste: **90,00% accuracy e 90,14% F1 macro** |

O resultado com `lr=0,0001` é consistente com a hipótese de que a taxa de aprendizado alta contribuía para o platô. Porém, a rodada bem-sucedida também mudou o weight decay e a seed em relação a algumas tentativas anteriores; portanto, não é uma ablação que isola causalmente apenas a taxa de aprendizado. A conclusão prática é que a configuração de Adam precisa ser ajustada para este cenário.

## 5. Conclusões e limites

1. **Original + SGD foi a melhor combinação medida** neste conjunto de rodadas.
2. **Adam aprendeu com equalização após reduzir a taxa de aprendizado**, chegando a 90,00% de accuracy no teste; as tentativas iniciais em taxas maiores ficaram próximas de 20%.
3. **Equalização + SGD não atingiu o resultado do artigo** nesta execução, apesar de aprender bem acima do platô inicial.
4. Os valores do artigo são referências, não uma reprodução controlada em todos os detalhes. Há uma rodada final por combinação, e a configuração de Equalização + Adam difere das outras cinco.
5. Os resultados de teste devem ser lidos como avaliação final das configurações registradas; a escolha do melhor checkpoint foi feita pela validação, não pelo teste.

O relatório histórico [resultados_squeezenet.md](./resultados_squeezenet.md) trata de outra série, com checkpoints da SqueezeNet 1.1 e sem logs de época. Para as métricas e tabelas desta série, use também [tabelas_apresentacao_squeezenet.md](./tabelas_apresentacao_squeezenet.md).
