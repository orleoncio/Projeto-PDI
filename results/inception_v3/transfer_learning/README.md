# Resultados leves da Inception V3 E3

A rodada oficial `e3-60epochs` inclui os seis cenários de treino e a avaliação final. Os arquivos foram importados do ZIP de relatório com SHA-256 `b7d09b4c7f807d0f79d7254304853626d8d16583cf256789b6da40f9b43c8693`.

- [Seleção congelada](e3-60epochs/configs/selection.json) com o manifesto compartilhado e os hashes dos modelos científicos.
- [Métricas por checkpoint](e3-60epochs/metrics/summary.csv), [comparações pareadas](e3-60epochs/metrics/comparisons.csv) e [métricas por classe](e3-60epochs/metrics/per_class.csv).
- [Análises fatoriais 2² e 2³](e3-60epochs/metrics/factorial.csv) e [figuras de convergência e matrizes de confusão](e3-60epochs/figures/).

Os pesos e snapshots ficam no Drive. O notebook usa esta pasta em modo `report` e dispensa montagem do Drive. [Notebook da E3](../../../treinamento_inception_v3_transfer_learning_colab.ipynb) · [Auditoria e protocolo](../../../docs/inception_v3_transfer_learning.md) · [Tabelas para apresentação](../../../docs/tabelas_apresentacao_inception_v3_e3.md)
