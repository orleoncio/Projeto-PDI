# Inception V3 E2 · Treinamento de 60 épocas

## Objetivo e metodologia

A E2 compara os efeitos do pré-processamento e do otimizador na acurácia da Inception V3. O desenho cruza imagens originais, expansão de contraste e equalização de histograma com SGD e Adam, em seis cenários. A avaliação cobre as épocas 30 e 60 de cada treino, a época escolhida pela validação e o efeito de recalibrar a BatchNorm. A época 30 da E2 é um checkpoint intermediário de um treino de 60 épocas. A E1 tinha treinos próprios de 30 épocas, sem partição de validação. [Protocolo da E1](descobertas_inception_v3_artigo.md)

### Dados e auditoria

A auditoria SHA-256 examinou os 13.597 registros de origem. A única interseção binária encontrada entre os arquivos originais de treino e teste foi `train/0.png` e `test/0.png`, ambas de classe 0. A imagem de treino foi excluída logicamente antes da divisão, e o teste original foi preservado. A estratificação por imagem, com 10% de validação e seed 42, gerou **9.788 imagens de treino, 1.088 de validação e 2.720 de teste**. Todos os cenários usaram o manifesto de SHA-256 `0d8a77c5cc66720758c391467142fb566e2e7079a7d900b0e997472e92d07dce`. [Manifesto da divisão](../../results/inception_v3/60_epochs/splits/hep2_split.jsonl)

O repositório fornece nomes e classes, mas não uma correspondência verificável entre imagens e espécimes. O isolamento por espécime e a sobreposição de imagens visualmente semelhantes permanecem sem verificação.

### Treino, seleção e avaliação

Cada execução usou a Inception V3 do TorchVision com inicialização aleatória, seis classes, resolução RGB de 224 × 224, batch 32, seed 42, dois workers e CrossEntropyLoss. O treino aplicou flips horizontais e verticais e rotações em múltiplos de 90°. SGD usou LR 0,01 e momentum 0,9, e Adam usou LR 0,001. O weight decay foi zero. Os seis cenários usaram Tesla T4, PyTorch `2.14.1+cu130` e AMP no treino. A normalização adicional, o scheduler e o classificador auxiliar ficaram desativados. [Configurações e procedência](../../results/inception_v3/60_epochs/configs/)

A melhor época de cada cenário foi escolhida pela maior acurácia de validação do treino original, seguida de menor loss e da época mais antiga em caso de empate. Para essa época, a variante preferida foi escolhida pela maior acurácia e depois pela menor loss de validação medida na avaliação determinística. Em empate completo, a variante original tem prioridade. As épocas, variantes, decisões e hashes foram congelados antes da avaliação de teste. Para cada cenário, as épocas 30, 60 e a escolhida pela validação foram avaliadas com e sem recalibração. [Manifesto de seleção](../../results/inception_v3/60_epochs/configs/evaluation--v2-60epochs/selection.json)

A recalibração reinicializou as estatísticas acumuladas das 94 camadas BatchNorm em uma cópia FP32 de cada modelo. Foi usada apenas a partição de treino efetiva, em ordem fixa, com a média cumulativa por lote, sem augmentation, dropout ou atualização de parâmetros. O processo verificou a igualdade exata dos parâmetros e buffers externos à BatchNorm. A avaliação determinística de treino, validação e teste produziu loss, acurácia, precisão, recall e F1 macro, métricas por classe e matrizes de confusão. [Métricas por partição](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/summary.csv) · [Matrizes e métricas por classe](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/details.json)

## Resultados

### E2 na época 60 e seleção pela validação

**Original + Adam recalibrado na época 60** teve a maior acurácia de teste entre as 36 linhas avaliadas, **97,50%**, com **97,36% de F1 macro**. A escolha pela validação nesse cenário foi o checkpoint da **época 46 com BatchNorm original**. Ele teve **97,61% de acurácia de validação**, **96,58% de acurácia de teste** e **96,50% de F1 macro no teste**. Na comparação de época fixa com a E3, esse cenário contribui com o checkpoint da E2 da **época 60 com BatchNorm original**, que obteve **97,39% de acurácia** e **97,22% de F1 macro**. [Métricas finais](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/summary.csv) · [Tabelas da E2](tabelas_apresentacao_inception_v3_e2.md) · [Comparação E2 × E3](tabelas_apresentacao_inception_v3_e3.md)

### Épocas 30 e 60 dentro da E2 e efeito da BatchNorm

Na avaliação com BatchNorm recalibrada, a acurácia de teste aumentou da época 30 para a 60 nos seis cenários. O menor aumento foi **0,26 ponto percentual** em Equalização + Adam. Os maiores foram **2,06 pontos** em Contraste + SGD e Equalização + SGD. Esse contraste compara pontos do mesmo treino de 60 épocas, com a mesma divisão e o mesmo protocolo.

Os ganhos mais expressivos da recalibração foram **Equalização + Adam na época 30**, de **46,65% para 94,63%** no teste (**+47,98 pontos percentuais**), e **Contraste + Adam na época 60**, de **88,97% para 96,65%** (**+7,68 pontos**). Os pares usam os mesmos pesos treináveis. O resultado evidencia a sensibilidade das previsões às estatísticas acumuladas da BatchNorm nesses checkpoints. [Comparações e deltas](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/comparisons.csv)

### Comparação com a E1 e com o artigo

Sem recalibração, a acurácia de teste da época 60 da E2 superou a E1 de 30 épocas em cinco dos seis cenários. **Original + Adam** chegou a **97,39%**, **0,15 ponto percentual** abaixo da acurácia publicada de **97,54%** para o cenário correspondente. Com recalibração, a E2 chegou a **97,50%** nesse cenário. As configurações da E1 e da E2 diferem também na composição do treino, no uso de validação e na seleção de pesos. O contraste implementado no repositório usa `ImageEnhance.Contrast` com fator 1,5, enquanto o artigo descreve *contrast stretching*. As comparações entre fontes refletem essas diferenças de protocolo. [Referências numéricas](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/baselines.csv) · [Histórico da E1](descobertas_inception_v3_artigo.md) · [Artigo de referência](https://doi.org/10.22456/2175-2745.143545)

### Generalização, curvas e tempo

O *generalization gap* foi calculado como a acurácia no treino avaliado deterministicamente menos a acurácia de validação ou teste, em pontos percentuais. Entre as seis variantes preferidas, o gap de treino para teste ficou entre **1,88 e 3,08 pontos percentuais**. As curvas usam as métricas registradas durante cada época. Sua série de treino inclui augmentation, ao passo que a acurácia de treino usada no gap vem da avaliação determinística do checkpoint.

A soma dos seis tempos computados de treino e validação foi de **4 h 49 min 53 s**. Por cenário, ela variou de **46 min 17 s** a **52 min 33 s**. Essa medida soma os segundos registrados por época e exclui intervalos entre sessões e gravação de checkpoints. [Tempos e gaps por cenário](tabelas_apresentacao_inception_v3_e2.md#generalização-e-tempo) · [Curvas e matrizes de confusão](../../results/inception_v3/60_epochs/figures/evaluation--v2-60epochs/)

### Análise fatorial 2²

O fator A compara SGD (−) e Adam (+). No experimento I, B compara original (−) e contraste (+). No II, B compara equalização (−) e contraste (+). Com os tratamentos na ordem `(--), (+-), (-+), (++)`, a resposta é a acurácia de teste em porcentagem. Os efeitos são duas vezes os coeficientes do contraste, e as contribuições são calculadas por `4q²` para A, B e AB, divididas pela soma desses três termos.

Na E2 da época 60 recalibrada, as contribuições de **otimizador / pré-processamento / interação** foram **94,20% / 3,88% / 1,92%** no experimento I e **50,04% / 27,06% / 22,90%** no II. No artigo, o pré-processamento predominou, com **96,11%** e **98,21%**. A distribuição das contribuições também mudou dentro da E2 quando se recalibrou a BatchNorm. Essa análise descreve a variação entre os quatro tratamentos observados de cada experimento. Uma execução por cenário impede estimar o erro experimental entre réplicas ou inferir significância. [Coeficientes, efeitos e contribuições](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/factorial.csv)

## Recuperação e procedência

Original + SGD começou com o código de `7a3434e`. Durante o treino, o armazenamento montado no Colab apresentou divergências entre os arquivos gravados sob nomes fixos e os hashes esperados pela rotação. A época 34 foi recuperada primeiro. Após nova falha na rotação, o checkpoint íntegro da época 37 foi migrado, e o treino continuou da época 38. A correção passou a gerar arquivos imutáveis com nomes exclusivos e confirmar a geração por SHA-256 antes de limpar snapshots obsoletos. O modelo, a divisão e a rotina de treino foram preservados. Os demais cenários começaram com o pacote corrigido. [Log de Original + SGD](https://drive.google.com/file/d/17NdKs-6_m9VEDczmMTJ6uZGQ72DXAbot/view)

As configurações dos outros cinco cenários não registram um commit Git inicial. Seus hashes de código coincidem com os arquivos do pacote corrigido. O avaliador e o gerador de relatórios versionados também coincidem com esse pacote. O registro de procedência contém os hashes dos pacotes e dos 31 arquivos verificados no Drive. O notebook da entrega usa Python e abre em modo de consulta local. [Registro de procedência](../../results/inception_v3/60_epochs/configs/provenance.json)

## Limitações e conclusão

**O conjunto de teste já havia sido utilizado na E1**, e suas métricas já eram conhecidas no projeto. Na execução da E2, a seleção foi congelada pela validação antes da avaliação final do teste. Além disso, há uma única execução por cenário, a divisão é por imagem e a auditoria binária tem alcance limitado. Os resultados descrevem este dataset e esta configuração experimental.

Original + Adam teve o maior resultado de teste observado e o maior resultado de teste entre as seis variantes escolhidas por validação, em checkpoints diferentes. A recalibração alterou substancialmente alguns resultados e a contribuição dos fatores no fatorial. A melhoria entre as épocas 30 e 60 nos seis cenários recalibrados é uma comparação interna à E2. As diferenças entre E1, E2 e artigo também refletem as mudanças metodológicas.

## Reprodução

A rodada publicada da Inception V3 E2 usa o identificador `v2-60epochs` e o pacote histórico `InceptionV3_V2_checkpoint_safe.zip`. Esses nomes são os registrados na seleção e na procedência da execução. Use os identificadores históricos ao reproduzir a rodada. [Procedência dos artefatos](../../results/inception_v3/60_epochs/configs/provenance.json) · [Guia de retomada da E2](retomada_inception_v3_e2.md)

- Para consultar a entrega, abra o [notebook E2](../../notebooks/treinamento_inception_v3_60epochs_colab.ipynb) e execute em `MODE = "report"` com um kernel Python. O modo padrão lê os arquivos versionados localmente.
- Para conferir a divisão, execute `python3 -m data.inception_v3_split --output-root results/inception_v3/60_epochs --check` na raiz do repositório.
- Para reproduzir a avaliação, use os checkpoints já gravados em `/content/drive/MyDrive/Projeto-PDI/InceptionV3_60epochs/` e a seleção arquivada. No Colab, monte o Drive, mantenha `RUN_ID = "v2-60epochs"` e configure `MODE = "evaluate"` com `EVALUATION_ACTION = "final"` e `SELECTION_SHA256 = "827d07815afe86e7895168f0ad10acdd4d6eb2d24955d8ab724e4f9730893b26"`. A execução confirma o ambiente usado na seleção, Tesla T4 e PyTorch `2.14.1+cu130`. A seleção existente permanece como referência para a reprodução.
- Para reproduzir o treino em outra ocasião, aplique as seis configurações de `configs/` em um novo `RUN_ID`. Uma retomada usa o mesmo cenário, identificador e ambiente da execução interrompida. A verificação de procedência permite a migração de armazenamento documentada. Mudanças de hardware ou de bibliotecas podem afetar os resultados.

## Referência

Lima, J. V. S. et al. *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*. Revista de Informática Teórica e Aplicada, 32(1), 33–39, 2025. [Artigo e DOI](https://doi.org/10.22456/2175-2745.143545)
