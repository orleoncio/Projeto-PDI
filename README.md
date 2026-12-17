# Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis

Este repositório contém a implementação dos experimentos apresentados no artigo científico **"Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis"**. O objetivo principal é reproduzir a metodologia original e, futuramente, explorar melhorias para alcançar resultados superiores.

## Sobre o Projeto

O diagnóstico baseado em imagens médicas utilizando aprendizado de máquina e aprendizado profundo depende fortemente da qualidade dos dados de entrada e da eficiência dos algoritmos de otimização. Este projeto implementa o fluxo experimental descrito no estudo de referência para analisar o impacto dessas variáveis.

## Artigo Base

* **Título:** Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis
* **Descrição:** Estudo sobre a influência de técnicas de pré-processamento de imagens e otimizadores no desempenho de modelos voltados para a detecção de doenças autoimunes.

## Estrutura do Repositório

```text
├── data/            # Carregamento e divisão do dataset HEp-2
├── dataset/         # Imagens e CSVs de treino/teste
├── docs/            # Documentação, relatórios, tabelas, referências e diagramas
├── models/          # Arquiteturas CNN (VGG-16, SqueezeNet, Inception V3, ResNet-50)
├── notebooks/       # Notebooks Google Colab para treino e análise
├── optimizers/      # Fábrica e configurações de otimizadores (SGD, Adam)
├── preprocessing/   # Técnicas de pré-processamento (contraste, equalização)
├── results/         # Checkpoints, métricas, figuras e relatórios gerados
├── scripts/         # Scripts utilitários (empacotamento, etc.)
├── tests/           # Testes automatizados
├── training/        # Loops de treino, avaliação e protocolos
├── main*.py         # Scripts CLI de entrada para treino/avaliação na raiz
└── README.md        # Documentação principal do repositório
```

## Treinamento e Replicação da VGG-16

A [VGG-16](models/vgg16.py) (Simonyan & Zisserman, 2014) está disponível em `models/vgg16.py`, configurada com as 16 camadas com pesos treináveis (13 convolucionais com filtros 3x3 e 3 totalmente conectadas) ajustadas para as 6 classes de células HEp-2 e sem pesos pré-treinados (`weights=None`), em total conformidade com a metodologia do artigo.

O treinamento e a avaliação podem ser executados via terminal ou no Google Colab ([treinamento_vgg16_colab.ipynb](notebooks/treinamento_vgg16_colab.ipynb)):

```bash
# Treinamento com SGD (Imagem Original)
python main_vgg16.py --optimizer sgd --epochs 30 --batch-size 32

# Treinamento com Adam (Imagem Original)
python main_vgg16.py --optimizer adam --epochs 30 --batch-size 32
```

### Resultados Experimentais Obtidos (Confrontação com o Artigo - Tabela 3)

| Otimizador | Métrica | Artigo Oficial (%) | Nosso Treino (%) | Diferença ($\Delta$) | Diagnóstico Metodológico |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **SGD** | **Accuracy** | 98.16% | **96.07%** | **-2.09%** | Treino do zero (60 épocas, $D_4$ + `CosineAnnealingLR` + `val_split=0.15`) |
| **SGD** | **F1-score** | 98.05% | **96.11%** | **-1.94%** | Equilíbrio entre precision e recall |
| **SGD** | **Precision** | 98.14% | **96.05%** | **-2.09%** | |
| **SGD** | **Recall** | 97.98% | **96.23%** | **-1.75%** | |
| **ADAM** | **Accuracy** | 19.96% | **21.73%** | +1.77% | **Replicação perfeita do colapso do artigo** |
| **ADAM** | **F1-score** | 5.55% | **5.95%** | +0.40% | Mínimo local severo / subajuste |
| **ADAM** | **Precision** | 3.33% | **3.62%** | +0.29% | |
| **ADAM** | **Recall** | 16.67% | **16.67%** | **0.00%** | Predição de classe única ($1/6 = 16.67\%$) |

> 📄 Para uma análise aprofundada sobre a dinâmica do treinamento, a influência do otimizador e o impacto de *Transfer Learning*, consulte o [Relatório Técnico da VGG-16](docs/vgg16/descobertas_vgg16_artigo.md).

## Treinamento da SqueezeNet

A [SqueezeNet 1.0 e 1.1 do torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_0.html) está disponível em `models/squeezenet.py`, com seis classes e sem pesos pré-treinados (padrão `1.0`, conforme o artigo). O treinamento reutiliza o dataset (removendo a duplicata `0.png` entre treino e teste), o otimizador e o laço de treino compartilhados, seguindo o [guia de uso das CNNs](docs/guia_uso_cnns.md).

Na raiz do projeto, compare Adam e SGD nos três cenários mantendo um desenho fatorial 2² controlado (mesmos hiperparâmetros por otimizador, `CosineAnnealingLR` no SGD e `--normalize` para padronização por canal):

```bash
python main_squeezenet.py --version 1.0 --preprocessing none --optimizer adam --lr 0.001 --normalize --epochs 60 --batch-size 32
python main_squeezenet.py --version 1.0 --preprocessing none --optimizer sgd --lr 0.01 --scheduler cosine --normalize --epochs 60 --batch-size 32
python main_squeezenet.py --version 1.0 --preprocessing contrast_expansion --optimizer adam --lr 0.001 --normalize --epochs 60 --batch-size 32
python main_squeezenet.py --version 1.0 --preprocessing contrast_expansion --optimizer sgd --lr 0.01 --scheduler cosine --normalize --epochs 60 --batch-size 32
python main_squeezenet.py --version 1.0 --preprocessing histogram_equalization --optimizer adam --lr 0.001 --normalize --epochs 60 --batch-size 32
python main_squeezenet.py --version 1.0 --preprocessing histogram_equalization --optimizer sgd --lr 0.01 --scheduler cosine --normalize --epochs 60 --batch-size 32
```

O treinamento usa penalização L2 (`weight_decay=2e-4`), valor da [implementação de referência da SqueezeNet](https://github.com/forresti/SqueezeNet/blob/master/SqueezeNet_v1.0/solver.prototxt). Para SGD em HEp-2, o padrão atualizado utiliza LR inicial `0.01` com `CosineAnnealingLR` (`--scheduler cosine`), pois o decaimento linear com `0.003` interrompia a convergência na equalização de histograma. Uma fração estratificada de 10% do conjunto de treino seleciona o melhor checkpoint, sem usar o teste nessa escolha. Ajuste a taxa com `--lr` e a penalização com `--weight-decay`.

Exemplo de comparação de taxas no SGD. `--skip-test` impede consultar o teste durante a busca; compare a melhor `Val Acc` entre execuções com a mesma semente. Para medir o resultado final, use `--eval-only` com a taxa selecionada:

```bash
python main_squeezenet.py --optimizer sgd --lr 0.003 --seed 42 --skip-test
python main_squeezenet.py --optimizer sgd --lr 0.01 --seed 42 --skip-test
python main_squeezenet.py --optimizer sgd --lr 0.01 --seed 42 --eval-only
```

Os checkpoints incluem a versão, a taxa, o weight decay, a fração de validação, a semente, o scheduler e a normalização no nome para preservar resultados de configurações anteriores.

O script seleciona GPU quando disponível, imprime accuracy, precision, recall e F1-score no conjunto de teste e salva cada checkpoint na pasta `results/`. `contrast_expansion` aplica o aumento de contraste já implementado no projeto (fator 1.5). Também aceita `--eval-only` para avaliar um checkpoint existente.

No Colab, ative a GPU, disponibilize o projeto e o dataset, entre na raiz do projeto e execute os comandos com `!python -u`. O notebook com as seis execuções e a célula de análise fatorial 2² está em [treinamento_squeezenet_colab.ipynb](notebooks/treinamento_squeezenet_colab.ipynb); os resultados medidos e o diagnóstico técnico estão em [descobertas_squeezenet_artigo.md](docs/squeezenet/descobertas_squeezenet_artigo.md) e [tabelas_apresentacao_squeezenet.md](docs/squeezenet/tabelas_apresentacao_squeezenet.md).

## Inception V3

As três edições avaliam os mesmos seis cenários, combinando imagens originais, expansão de contraste e equalização de histograma com SGD ou Adam.

| Edição | Treinamento | Resultados |
|---|---|---|
| E1 | 30 épocas com pesos aleatórios, sem partição de validação | [Relatório da E1](docs/inception_v3/descobertas_inception_v3_artigo.md) · [Tabelas da E1](docs/inception_v3/tabelas_apresentacao_inception_v3.md) |
| E2 | 60 épocas com pesos aleatórios e divisão auditada de treino, validação e teste | [Relatório da E2](docs/inception_v3/inception_v3_60epochs.md) · [Tabelas da E2](docs/inception_v3/tabelas_apresentacao_inception_v3_e2.md) |
| E3 | 60 épocas com pesos ImageNet, usando a divisão e o protocolo de treino da E2 | [Relatório da E3](docs/inception_v3/inception_v3_transfer_learning.md) · [Tabelas da E3](docs/inception_v3/tabelas_apresentacao_inception_v3_e3.md) |

Na época 60, a acurácia média dos seis cenários passou de **93,13% na E2 para 96,69% na E3**. O F1 macro passou de **93,32% para 96,43%**. Essa comparação usa as estatísticas originais de BatchNorm. O notebook da E3 abre em modo de consulta e apresenta os resultados já versionados, sem precisar de GPU ou Google Drive. [Notebook da E3](notebooks/treinamento_inception_v3_transfer_learning_colab.ipynb) · [Artefatos científicos](results/inception_v3/transfer_learning/README.md)

## Trabalhos Futuros e Melhorias

Além da replicação fiel do artigo original, o escopo futuro deste projeto inclui:
* Explorar pipelines de pré-processamento avançados para aprimorar a extração de características.

---
*Criado para fins de pesquisa, replicação e aprimoramento contínuo em aprendizado de máquina aplicado à saúde.*
