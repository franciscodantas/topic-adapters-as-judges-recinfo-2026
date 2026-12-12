# Reprodução dos experimentos

Esta pasta reúne o código, as predições e os resultados da reprodução de *Topic-Specific Classifiers are Better Relevance Judges than Prompted LLMs* (SIGIR 2026). O ponto de partida para a escrita é o [resumo dos resultados](resultados/resultados-finais.json), acompanhado da [Figura 3 corrigida](resultados/figura3/figura3-reproducao-corrigida.png) e das [métricas por tópico](resultados/figura3/figura3-metricas-por-topico.parquet). [Artigo](https://doi.org/10.1145/3805712.3809713)

## Estrutura

| Pasta | Conteúdo |
|---|---|
| [scripts/](scripts/) | Preparação de dados, treinamento, filas em PowerShell e geração da figura. `scripts/original/train.py` é a cópia do código dos autores usada pelo script de treino. |
| [notebooks/](notebooks/) | Notebook adaptado para as Tabelas 3 e 4, escores locais em `scores.parquet` e notebooks originais de referência em `originais/`. |
| [data/external/](data/external/) | Julgamentos públicos do Robust04, candidatos públicos do DL20, rankings locais e dados preparados por tópico. |
| [predicoes/publicadas/](predicoes/publicadas/) | Predições dos adaptadores e dos LLMs publicadas pelos autores. |
| [predicoes/treinos/](predicoes/treinos/) | `predictions.json` e `metrics.json` dos treinos locais, agrupados por coleção e tamanho solicitado. As pastas com sufixo `_normalizacao_lote` contêm a rodada corrigida. |
| [resultados/](resultados/) | Figura 3, métricas por tópico, CSVs por lote e resumo das comparações que entram no relatório. |

Os pesos dos adaptadores, os logs de execução e os arquivos com textos de passagens do MS MARCO ficam na cópia local. As figuras e as métricas podem ser regeneradas a partir das predições e dos resultados salvos. Para regenerar os rankings locais, obtenha o arquivo `msmarco-passagetest2020-top1000.tsv.gz` na [página oficial do MS MARCO](https://microsoft.github.io/msmarco/TREC-Deep-Learning-2020#passage-ranking-dataset) e coloque-o em `data/external/`.

## Gerar a Figura 3

Execute os comandos no PowerShell, a partir da raiz do repositório, com a `.venv` do projeto. Os dois comandos usam a CPU.

```powershell
& ".\.venv\Scripts\python.exe" -X utf8 ".\reprodução\scripts\recalcular_figura3_robust04.py"
& ".\.venv\Scripts\python.exe" -X utf8 ".\reprodução\scripts\montar_figura3.py" --corrigida
```

1. `recalcular_figura3_robust04.py` cruza as predições publicadas com os qrels do NIST, por tópico e documento. Usa o arquivo público já salvo e faz o download se ele estiver ausente. O resultado é `resultados/figura3/figura3-robust04-metricas.parquet`. Com `--auditar`, o script verifica a cobertura dos julgamentos e a lista de tópicos sem recalcular as métricas.
2. `montar_figura3.py --corrigida` lê os `metrics.json` do DL19 e DL20 nas pastas `_normalizacao_lote` e o Parquet do Robust04. Gera os painéis de F1, precisão, revocação e acurácia em `resultados/figura3/figura3-reproducao-corrigida.png`. Sem `--corrigida`, o script gera a figura da rodada anterior a partir dos CSVs.

O [Parquet consolidado](resultados/figura3/figura3-metricas-por-topico.parquet) e o [JSON de resultados finais](resultados/resultados-finais.json) são os arquivos de referência preparados para a escrita. O Parquet reúne as duas rodadas de DL19 e DL20 e as métricas recalculadas do Robust04. Os comandos acima atualizam o Parquet do Robust04 e a imagem. Os dois arquivos consolidados registram a rodada já concluída.

### Executar novamente um treino

O exemplo abaixo usa o PyTorch com CUDA configurado em `.venv/cuda-cu126`. A segunda linha inicia um novo treino, salvando-o em uma nova subpasta de `predicoes/treinos/`.

```powershell
& ".\reprodução\scripts\treinar_dl20_cuda.ps1" -Verificar
& ".\reprodução\scripts\treinar_dl20_cuda.ps1" -Colecao dl19 -Topico 359349 -Tamanho 64 -NormalizarLoteEfetivo
```

O modo corrigido usa microlotes de 4 e acumulação de 16. A perda é normalizada pela soma dos pesos dos exemplos de cada atualização, inclusive quando o grupo está incompleto. O script confere a divisão contra as predições da rodada anterior. `rodar_normalizacao_64.ps1` e `rodar_normalizacao_restante.ps1` retomam as filas corrigidas e pulam os tópicos que já têm métricas salvas. Os scripts `rodar_figura3_dl20.ps1` e `rodar_figura3_dl19.ps1` correspondem às filas da rodada anterior.

### Recalcular as Tabelas 3 e 4

Abra [`notebooks/eval-trecdl-llm.ipynb`](notebooks/eval-trecdl-llm.ipynb) no JupyterLab com o kernel da `.venv`.

- Execute as quatro primeiras células de código para calcular o **α de Krippendorff** com os julgamentos humanos e as predições publicadas. O monoT5 com 256 exemplos obteve **0,876776**, que arredonda para **0,877**.
- Para repetir a **avaliação com rankings locais**, execute a célula que começa com `import trectools` e a seguinte, que grava `scores.parquet`. Os três rankings já estão em `data/external/dl20-passages-runs/`. A célula anterior, que começa com `from csv import QUOTE_NONE`, pode regenerá-los a partir dos candidatos públicos.
- A partir do `scores.parquet` já salvo, execute as células finais começando pela que contém `pd.read_parquet("scores.parquet")`. Elas calculam as correlações por tópico, mostram a comparação nas consultas em comum e fazem os testes pareados alinhados pelo ID da consulta.

## Comparação com GPT-4o e outros LLMs

### Concordância com os julgamentos humanos (Tabela 3)

Recalculamos o **α de Krippendorff** com os julgamentos humanos do DL20 e as predições publicadas pelos autores. Esse cálculo usa os rótulos dos pares consulta–passagem e independe dos rankings dos sistemas. A tabela mostra o maior α entre as configurações publicadas de cada LLM, junto do monoT5 com 256 exemplos por tópico. O resultado de GPT-4o se refere ao modelo avaliado no artigo. [Todas as configurações e valores](resultados/resultados-finais.json)

| Juiz | Configuração | α |
|---|---|---:|
| **monoT5 com LoRA** | 256 julgamentos de treino por tópico | **0,877** |
| Qwen3-Next | Prompt de Arabzadeh e Clarke, 8 exemplos | 0,575 |
| GPT-4o | UMBRELA, sem exemplos no prompt | 0,539 |
| GPT-OSS | Prompt de Arabzadeh e Clarke, 8 exemplos | 0,528 |
| MiniMax | Prompt de Arabzadeh e Clarke, 8 exemplos | 0,514 |
| Ministral-3 | Prompt de Arabzadeh e Clarke, sem exemplos no prompt | 0,486 |

### Correlação e testes com rankings locais (adaptação das Tabelas 3 e 4)

Como as submissões oficiais do DL20 estavam inacessíveis, usamos três rankings gerados sobre os candidatos públicos do MS MARCO. Mantivemos esses rankings fixos e recalculamos o nDCG com cada fonte de julgamentos. Os valores abaixo são **médias do ρ de Spearman por tópico**, nas consultas em que os três métodos têm correlação definida. [Notebook da avaliação local](notebooks/eval-trecdl-llm.ipynb)

| Métrica | Consultas em comum | Baseline | Qwen3-Next com 8 exemplos | monoT5 com 256 exemplos |
|---|---:|---:|---:|---:|
| nDCG@10 | 17 | 0,6765 | 0,6392 | **0,8824** |
| nDCG@50 | 30 | 0,5833 | 0,7167 | **0,8500** |

No teste pareado unilateral entre monoT5 e Qwen3-Next, obtivemos **p = 0,0267** em nDCG@10 (39 pares) e **p = 0,1006** em nDCG@50 (46 pares). Só o primeiro ficou abaixo de 0,05 antes de correção por comparações múltiplas. O teste usa mais consultas porque exige resultados dos dois juízes, enquanto a tabela também exige a correlação do baseline. Os testes locais que incluem GPT-4o e outras configurações do Qwen3 estão no [resumo dos resultados](resultados/resultados-finais.json).

Assim, a concordância com os rótulos humanos foi reproduzida a partir das predições publicadas. Os valores de Spearman e dos testes pareados acima são da avaliação local. A reprodução dos valores publicados de ranking e significância depende das submissões oficiais ou dos escores intermediários. A correção da perda nos retreinos da Figura 3 não altera estas tabelas.

## Diferenças e resultados pendentes

| Parte do artigo | Situação nesta reprodução |
|---|---|
| **Figura 2** | Pendente. Retreinar no Robust04 com divisão 80/20 exige os textos dos TREC Disks 4 e 5. Os logs originais de teste permitiriam reconstruir os boxplots. |
| **Figura 3** | DL19 e DL20 retreinados para 64, 128, 192 e 256 exemplos solicitados. Robust04 recalculado a partir das predições publicadas. O retreino do Robust04 depende do corpus, e a divergência de precisão com a figura publicada permanece. |
| **Figura 4** | Pendente. A subamostragem depende das submissões oficiais de Robust04, DL19 e DL20 ou dos resultados intermediários da avaliação original. |
| **Tabela 3** | O α foi recalculado com as predições publicadas. As correlações com os três rankings locais são uma avaliação adaptada. Os valores exatos publicados exigem as submissões originais do DL20 ou seus escores intermediários. |
| **Tabela 4** | Os testes pareados foram calculados para os rankings locais. Os testes publicados dependem dos escores das submissões originais do DL20. |

Na Figura 3, os tamanhos no eixo são **solicitados**. A tabela por tópico registra o total efetivo quando a cota de negativos não pôde ser preenchida. Os retreinos locais usam documentos únicos e uma divisão fixa entre treino e teste. Em 24 tópicos do DL20 no lote de 192, a rodada corrigida também passou a usar workers persistentes.

Para Robust04, foram usados os **48 tópicos** listados no notebook dos autores. O artigo declara 47, mas as estatísticas publicadas sobre os julgamentos coincidem com as desses 48 tópicos. A precisão recalculada ficou entre **0,164 e 0,437** e a matriz de confusão coincidiu com a saída salva no notebook. Os logs completos usados para gerar a figura publicada ajudariam a esclarecer a divergência.
