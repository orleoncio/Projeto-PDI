# Inception V3 E3 · Fine-tuning com pesos ImageNet

A E3 testa se a inicialização no ImageNet afeta a acurácia, o F1 macro, a convergência e a generalização da Inception V3 na classificação de imagens HEp-2. A comparação principal usa os seis resultados publicados da E2 como controle histórico e seis novos treinos E3. A avaliação compara as predições de cada modelo com os rótulos reais. [Artigo de referência](https://doi.org/10.22456/2175-2745.143545) · [Protocolo e resultados da E2](inception_v3_60epochs.md)

## Protocolo

| Parâmetro | E2 e E3 |
|---|---|
| Entrada e classes | RGB 224 × 224, seis classes, interpolação bicúbica com antialias |
| Transformações | Pré-processamento do cenário, conversão para tensor e ausência de normalização adicional |
| Augmentation de treino | Espelhamentos horizontal e vertical, cada um com probabilidade 0,5, e rotação em múltiplos de 90° |
| Treino | 60 épocas, batch 32, seed 42, dois workers, CrossEntropyLoss |
| Otimizadores | SGD com LR 0,01 e momentum 0,9, ou Adam com LR 0,001. Weight decay zero em ambos |
| Modelo | Auxiliar e transformação interna de entrada desativados |
| Execução | AMP no treino em CUDA, Tesla T4 como referência, sem scheduler ou early stopping |

A E2 partiu de pesos aleatórios. A E3 carrega `Inception_V3_Weights.IMAGENET1K_V1` antes de remover o classificador auxiliar e adaptar a saída. Toda a rede participa do fine-tuning. O SHA-256 completo do arquivo oficial de pesos é `0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef`. A configuração de cada treino registra a versão e o hash do arquivo, os hashes da cabeça de classificação, o ambiente e os hashes de código. [Implementação do TorchVision](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/inception.html)

A cabeça da E3 é reconstruída em CPU pela fábrica histórica com seed 42. A E3 restaura o estado do RNG de CPU após essa construção, e os geradores dos DataLoaders mantêm as sementes da E2. O ambiente histórico registrou PyTorch `2.14.1+cu130`, TorchVision `0.29.1+cu130` e uma thread PyTorch. A reconstrução é repetível no ambiente local de verificação, que usa versões diferentes. A procedência publicada não inclui o tensor da cabeça anterior ao treino para uma verificação direta dos valores históricos.

## Dataset e procedência

O manifesto da E2 tem SHA-256 `0d8a77c5cc66720758c391467142fb566e2e7079a7d900b0e997472e92d07dce`. São 9.788 imagens de treino, 1.088 de validação e 2.720 de teste. A auditoria preserva a exclusão lógica de `train/0.png`, duplicata de `test/0.png`. Ela verifica os CSVs, caminhos, classes e hashes de todas as imagens. [Manifesto publicado](../../results/inception_v3/60_epochs/splits/hep2_split.jsonl)

O arquivo `data/hep2_dataset.py` usado pela E2 tem SHA-256 `4acd99a980234d2732d0c6c38f23b82cd46d58979b7cb3d2b6cdeae956be0ee4`, conforme as seis configurações publicadas e o merge `bf211aca`. O arquivo atual introduz rotinas de carregamento para outros fluxos. As definições de `Hep2Dataset`, `RandomRotate90`, `get_train_transform` e `get_original_transform` têm conteúdo idêntico nas duas versões. A E3 verifica os hashes dessas definições e dos componentes de treino compartilhados. As diferenças do launcher e do armazenamento legado de Original + SGD estão registradas na procedência da E2. [Configurações e procedência publicadas](../../results/inception_v3/60_epochs/configs/)

O ambiente registrado nos seis treinos da E3 foi Tesla T4, PyTorch `2.14.1+cu130` e TorchVision `0.29.1+cu130`. A comparação dos ambientes salvos mostrou uma diferença de versão do Pillow, de **11.3.0 na E2 para 13.0.0 na E3**. A E3 preservou as definições das transformações e os parâmetros do protocolo. [Ambientes registrados](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/report.json)

## Execução oficial e armazenamento

A rodada `e3-60epochs` completou os seis cenários. Original + Adam, Original + SGD e Expansão de contraste + SGD gravaram um snapshot por época e retiveram os dois mais recentes, das épocas 59 e 60. Os snapshots incluem os estados do otimizador, do AMP e dos geradores aleatórios. Cada cenário também publicou os pesos das épocas 30, 60 e da melhor época pela validação.

A fila inicial perdeu a conexão com o Colab quando iniciou Equalização de histograma + SGD, sem uma época confirmada para esse cenário. A primeira tentativa de Expansão de contraste + Adam chegou à época 60 no log, mas a pasta ativa do Drive mostrava confirmações até a época 50 e faltavam os arquivos finais. Durante a rodada, também foi relatado esgotamento da cota do Drive. Snapshots removidos da pasta ativa continuam ocupando espaço enquanto estiverem na Lixeira. A rodada usou uma nova execução de Expansão de contraste + Adam e concluiu os dois cenários de equalização com `SAVE_SNAPSHOTS = False`. [Cota e lixeira do Drive](https://support.google.com/drive/answer/14933051)

Os três cenários concluídos no modo sem snapshots mantiveram o modelo da época 30 em memória e publicaram os três modelos científicos após a época 60. Essa política evita a criação de snapshots por época. Se uma execução nesse modo for interrompida antes da publicação, o cenário recomeça da época 1. Uma queda de internet no cliente durante Equalização de histograma + Adam deixou o indicador do VS Code desatualizado. O histórico e os modelos no Drive confirmaram a conclusão da época 60. [Seleção oficial e modos de armazenamento](../../results/inception_v3/transfer_learning/e3-60epochs/configs/selection.json)

## Auditoria de publicação

O ZIP oficial tem SHA-256 `b7d09b4c7f807d0f79d7254304853626d8d16583cf256789b6da40f9b43c8693`. Os **44 membros leves** foram validados e importados com os bytes da exportação. A seleção congelada tem SHA-256 `4b52f502f802c3866ef35e01e43214dbc45956cf40d9d11698b4c8bc23ba710b`. Os seis históricos da E3 contêm as épocas **1 a 60**, sem lacunas ou duplicatas.

A auditoria cruzou as seis configurações, os seis históricos e os seis registros de conclusão com a seleção e com os checksums do Drive de **18 modelos científicos e seis snapshots de retomada**. Recalculou os suportes por classe, a acurácia, a precisão, o recall e o F1 macro a partir das matrizes de confusão. Também conciliou **36 linhas de métricas**, **216 linhas por classe** e **18 comparações**. As perdas foram conferidas entre os arquivos exportados. Os **52 termos dos fatoriais** foram reproduzidos a partir das acurácias de teste, com diferença numérica absoluta máxima de aproximadamente `1,42 × 10⁻¹⁴` na verificação em Python.

| Cenário | Épocas verificadas | Melhor época pela validação | Armazenamento |
|---|---:|---:|---|
| Original + SGD | 60 | 56 | Snapshots rotativos |
| Original + Adam | 60 | 44 | Snapshots rotativos |
| Expansão de contraste + SGD | 60 | 33 | Snapshots rotativos |
| Expansão de contraste + Adam | 60 | 58 | Modelos científicos |
| Equalização de histograma + SGD | 60 | 59 | Modelos científicos |
| Equalização de histograma + Adam | 60 | 45 | Modelos científicos |

[Métricas por checkpoint](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/summary.csv) · [Matrizes de confusão e métricas por classe](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/details.json) · [Fatoriais auditados](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/factorial.csv)

## Execução no Colab

Para consultar a rodada publicada localmente, abra o notebook no modo padrão `report` e execute as células. O relatório usa os artefatos versionados e dispensa GPU e montagem do Drive. As instruções a seguir descrevem a reprodução do fluxo no Colab.

1. Gere o ZIP com `python3 scripts/package_inception_v3_e3.py`. Abra o notebook no Colab ou no VS Code com kernel Colab, envie `.cache/colab/Projeto-PDI-E3.zip` para `/content/Projeto-PDI-E3.zip` e selecione uma Tesla T4.
2. Configure `MOUNT_DRIVE = True`, `MODE = "smoke"` e um `SMOKE_RUN_ID` novo. Execute a preparação, GPU, auditoria e smoke test. A célula faz uma época curta de Original + SGD e Original + Adam, cada uma com 16 lotes de treino de 32 em CUDA e um lote de validação. Os lotes de treino adicionais permitem o ajuste inicial da escala dinâmica do AMP. O teste em CPU usa dois lotes. Verifique a confirmação de gravação no Drive.
3. Reinicie ou reconecte o kernel para verificar que os checkpoints sobrevivem à sessão. Use o mesmo `SMOKE_RUN_ID` e `RESUME = True`; rode novamente para verificar a época 2 dos dois otimizadores. Para repetir apenas um deles, use `SMOKE_OPTIMIZER = "sgd"` ou `"adam"`. Registre GPU, AMP, tempos e tamanhos. Se a T4 tiver falta de memória, registre o erro com batch 32 para decidir o protocolo antes da rodada oficial.
4. Para iniciar uma nova rodada autorizada, use `MODE = "train"`, `CONFIRM_TRAINING = True`, um `RUN_ID` novo e o `SCENARIO` correspondente à célula. Com `TRAIN_SEQUENCE = False`, a célula roda apenas o cenário selecionado. Com `TRAIN_SEQUENCE = True`, ela roda esse cenário primeiro, depois segue a ordem das células e pula os cenários completos. Se a fila for interrompida, mantenha o mesmo `RUN_ID`. Use `RESUME = True` para retomar do último checkpoint quando `SAVE_SNAPSHOTS = True`. Com `SAVE_SNAPSHOTS = False`, o cenário pendente recomeça na época 1.
5. Após os seis treinos completos, use `MODE = "evaluate"` com `EVALUATION_ACTION = "freeze"`. Copie o SHA-256 da seleção em `SELECTION_SHA256` e mude a ação para `"final"`. O resultado final gera um ZIP leve que pode ser extraído na raiz do repositório. Em `MODE = "report"`, use `MOUNT_DRIVE = True` para consultar a cópia do Drive ou `False` para consultar a extração local. [Notebook da E3](../../notebooks/treinamento_inception_v3_transfer_learning_colab.ipynb)

O diretório `/content/drive/MyDrive/Projeto-PDI/InceptionV3_TransferLearning/` separa a E3 das edições anteriores. Ele guarda os logs, o manifesto, as configurações e o histórico. O smoke test em CUDA usa o subdiretório `smoke/`. [Arquivos científicos leves](../../results/inception_v3/transfer_learning/README.md)

Com `SAVE_SNAPSHOTS = False`, a fila preserva os cenários completos e grava apenas os três modelos científicos de cada cenário pendente após concluir a época 60. O prefixo `models-only--official--` separa os arquivos novos de tentativas anteriores. O modelo da época 30 fica em memória até a publicação. Se a sessão cair, execute a fila com o mesmo `RUN_ID`. O cenário interrompido começa da época 1 e os cenários publicados são pulados. Use `SAVE_SNAPSHOTS = True` para habilitar a rotação de snapshots e permitir retomada de época.

## Seleção, avaliação e limites

A melhor época de cada cenário é a de maior acurácia de validação, com menor loss e primeira época como desempates. As decisões e os hashes foram congelados antes de avaliar no teste. A comparação E2 × E3 inclui as épocas fixas 30 e 60 e uma comparação entre as épocas escolhidas pela validação de cada edição. Todas usam as estatísticas de BatchNorm do próprio checkpoint. A E1 entra como referência histórica de 30 épocas, pois seus treinos foram encerrados nessa época e não tinham uma partição de validação. O generalization gap é a acurácia do treino determinístico menos a da validação ou do teste, em pontos percentuais. O tempo soma os segundos de treino e validação por época, sem o tempo de gravação e os intervalos entre sessões.

Na época 60, a E3 melhorou a acurácia e o F1 macro em **cinco dos seis cenários** frente à E2. As médias passaram de **93,13% para 96,69% de acurácia** e de **93,32% para 96,43% de F1 macro**. Expansão de contraste + SGD obteve o melhor resultado da E3 na época fixa, com **97,94% de acurácia** e **97,88% de F1 macro**. Expansão de contraste + Adam teve o maior ganho de acurácia, **+7,32 pp**. Original + Adam caiu **1,32 pp** na época fixa. O checkpoint E3 da época 44, selecionado pela validação, alcançou **98,20% de acurácia** e **98,05% de F1 macro**.

Na época 30, a diferença média de acurácia E3 − E2 foi de **+11,27 pp**. Ao comparar a melhor época de cada edição, a diferença foi de **+2,38 pp**. O tempo acumulado de treino e validação foi de **4h38min26s** na E3 e **4h49min53s** na E2. Esses tempos descrevem as execuções registradas. [Comparações e tempos](../../results/inception_v3/transfer_learning/e3-60epochs/metrics/comparisons.csv)

As variantes recalibradas da E1 e da E2 são referências históricas. A E3 foi avaliada apenas com a BatchNorm original, variante usada na comparação principal. O artigo é uma referência externa e aplica *contrast stretching*. No projeto, a expansão de contraste usa `ImageEnhance.Contrast` com fator 1,5. [Comparação com o artigo e referências de BatchNorm](tabelas_apresentacao_inception_v3_e3.md)

A resolução e a ausência de normalização adicional mantêm o protocolo da E2 e podem não ser ótimas para fine-tuning. O conjunto de teste já foi usado no projeto. Uma única seed por condição, a ausência de validação externa, o controle histórico e diferenças de runtime limitam a interpretação à comparação descritiva. [Tabelas e análise fatorial](tabelas_apresentacao_inception_v3_e3.md)
