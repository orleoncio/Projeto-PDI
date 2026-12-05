# Inception V3 no HEp-2 · Protocolo de 60 épocas

## Objetivo e hipóteses

Comparar SGD e Adam para imagens originais, expansão de contraste e equalização de histograma. Medir também a diferença entre as épocas 30 e 60, a seleção por validação e o efeito da recalibração da BatchNorm. A V1 motiva a hipótese de que o efeito da recalibração varia por cenário. A V2 avalia essa hipótese com o protocolo definido antes do teste.

## Divisão e treinamento

A auditoria SHA-256 verificou os 13.597 registros de origem. Excluiu-se logicamente apenas `train/0.png` porque seu conteúdo coincide com `test/0.png` da classe 0. A divisão por imagem usa estratificação de 10%, seed 42, e contém 9.788 imagens de treino, 1.088 de validação e 2.720 de teste. O manifesto JSONL congelado registra classes, partições e hashes. Os seis cenários compartilham essa divisão. O repositório não fornece uma correspondência verificável entre imagens e espécimes, de modo que o isolamento por espécime permanece desconhecido.

São seis modelos inicializados do zero, com entrada RGB 224 × 224, seis saídas, batch 32, 60 épocas, CrossEntropyLoss, flips horizontal e vertical e rotações em múltiplos de 90°. Não se aplicam normalização adicional, scheduler, pesos pré-treinados ou classificador auxiliar. SGD usa LR 0,01 e momentum 0,9. Adam usa LR 0,001. O weight decay é zero. CUDA habilita AMP. A seleção do melhor checkpoint usa maior acurácia de validação, depois menor loss e depois a primeira época em caso de empate.

## Recalibração e avaliação

Os pesos das épocas 30, 60 e da melhor época pela validação são preservados. Para cada época distinta, uma cópia em FP32 é recalibrada com o treino efetivo, em ordem fixa e sem augmentation ou dropout. Apenas as 94 BatchNorm acumulam estatísticas, após reinicialização, com média cumulativa por lote. O procedimento verifica a igualdade exata dos parâmetros e dos buffers externos à BatchNorm. A melhor época é a selecionada no treino original. Nela, a variante preferida é escolhida pela validação com a mesma ordem de acurácia e loss e preferência pela original em empate completo. As versões original e recalibrada permanecem disponíveis para as comparações previstas.

**O conjunto de teste já foi usado na V1 e suas métricas já foram observadas no projeto.** A V2 deixa sua avaliação reservada para depois de congelar épocas, variantes, hashes e decisões de validação. A preparação não faz inferência em teste. Se a avaliação final for interrompida, os resultados de variantes já concluídas são reutilizados.

São reportados acurácia, precision, recall e F1 macro, métricas por classe, matrizes de confusão, loss, curvas, tempo e diferenças de acurácia entre o treino determinístico e as outras partições. Os resultados comparam as épocas 30 e 60, o melhor checkpoint, as variantes de BatchNorm, a V1 e os valores da Tabela 3 do artigo. V1 e V2 também diferem em composição do treino e seleção dos pesos. A implementação local de contraste usa `ImageEnhance.Contrast` com fator 1,5, diferença em relação ao *contrast stretching* descrito no artigo.

A análise fatorial é descritiva. A codificação de A é SGD − / Adam +. No experimento I, B é original − / contraste +. No II, B é equalização − / contraste +. A ordem dos contrastes é `(--), (+-), (-+), (++)`. Os efeitos são duas vezes os coeficientes e as contribuições relativas usam (4q^2), com a acurácia em porcentagem e os efeitos em pontos percentuais. Uma execução por cenário não permite estimar significância experimental.

## Execução no Colab e no terminal

Use Python 3.11 ou posterior com PyTorch, TorchVision, NumPy, pandas, Pillow, scikit-learn e Matplotlib. No Colab, abra [o notebook V2](../treinamento_inception_v3_60epochs_colab.ipynb). Ele aceita um clone com o código da V2 ou o ZIP `InceptionV3_V2.zip` enviado para `/content`. O ZIP contém código, dados e manifesto, sem pesos ou checkpoints.

1. Selecione um runtime com GPU. Em `smoke`, configure `MOUNT_DRIVE = True`, `DEVICE = "cuda"` e `RESUME = False`. A primeira execução termina na época 1 no Drive. Reconecte, remonte o Drive e execute com o mesmo `SMOKE_RUN_ID` e `RESUME = True` para terminar a época 2 e verificar a rotação.
2. Confira a capacidade do Drive e o teste curto antes do treino oficial. Use `train` com a confirmação do notebook, um cenário por execução e o mesmo `RUN_ID` para agrupar os seis cenários. Após interrupção, mantenha os argumentos e use `RESUME = True`.
3. Com os seis treinos completos, use `evaluate` com ação `prepare`. Guarde o SHA-256 da seleção. Para a avaliação final, use ação `final` com esse digest.
4. Para consultar os resultados no Drive, use `report` com `REPORT_ROOT = OUTPUT_ROOT` e montagem explícita. O relatório padrão lê artefatos versionados e pode ser aberto sem Drive ou PyTorch. Ao versionar resultados, copie apenas os artefatos leves de `configs`, `metrics`, `figures` e `splits` para os diretórios correspondentes em `results/inception_v3/60_epochs/`.

A raiz padrão da V2 é `/content/drive/MyDrive/Projeto-PDI/InceptionV3_60epochs/`. O notebook aceita `OUTPUT_ROOT` e os CLIs aceitam `--output-root`. Cada cenário mantém `latest_checkpoint.pth`, `previous_checkpoint.pth`, os modelos das épocas 30 e 60 e `best_validation.pth`. A avaliação grava as cópias recalibradas separadamente. O teto estimado para os seis cenários é de 6,34 GiB mais os temporários. Os checkpoints completos podem incluir uma cópia do melhor modelo anterior para recuperação após falha. A pasta V1 permanece em `/content/drive/MyDrive/Projeto-PDI/InceptionV3/`.

A retomada usa a última época confirmada, reconstrói o histórico a partir do checkpoint e exige a mesma configuração, divisão, código de treino e ambiente registrado. Uma época em andamento pode precisar ser repetida. Estados aleatórios e configuração não garantem equivalência entre GPUs, versões de bibliotecas ou diferentes ambientes. O bloqueio do escritor é local ao runtime. Use apenas uma sessão para gravar no mesmo cenário.

## Estado dos resultados

Os experimentos oficiais ainda estão pendentes. Os resultados da V1 permanecem no seu [relatório histórico](descobertas_inception_v3_artigo.md). Os testes de implementação e os experimentos breves não fornecem métricas científicas para a V2.

## Referência

Lima, J. V. S. et al. *Preprocessing and Optimizer Impact on Image-Based Autoimmune Disease Diagnosis*. Revista de Informática Teórica e Aplicada, 32(1), 33–39, 2025. [Artigo e DOI](https://doi.org/10.22456/2175-2745.143545).
