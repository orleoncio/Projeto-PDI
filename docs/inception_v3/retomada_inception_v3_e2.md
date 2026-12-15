# Retomada da Inception V3 E2

## Estado da entrega

Os seis cenários de 60 épocas e a avaliação final do grupo `v2-60epochs` foram concluídos. O notebook abre em modo `report` e lê a divisão e a tabela final no repositório. [Notebook E2](../../notebooks/treinamento_inception_v3_60epochs_colab.ipynb) · [Resultados finais](../../results/inception_v3/60_epochs/metrics/evaluation--v2-60epochs/summary.csv)

O teste curto `preflight-v2` passou em CUDA e confirmou a retomada da época 1 para a 2 no Drive. Durante o treino oficial de Original + SGD, falhas na rotação exigiram recuperar as épocas 34 e 37. O código corrigido foi usado da época 38 em diante e nos outros cinco cenários. [Procedência e recuperação](inception_v3_60epochs.md#recuperação-e-procedência)

## Consulta e reprodução

Para consultar os resultados, mantenha `MODE = "report"`. As tabelas acadêmicas e a metodologia estão no repositório. [Tabelas para apresentação](tabelas_apresentacao_inception_v3_e2.md) · [Relatório científico](inception_v3_60epochs.md)

Para reproduzir a avaliação com os pesos arquivados, use no Colab o mesmo `RUN_ID = "v2-60epochs"` e o SHA-256 da seleção registrado no relatório. Se a execução final for interrompida, use a mesma seleção para reaproveitar as avaliações já salvas no Drive. [Instruções de reprodução](inception_v3_60epochs.md#reprodução)
