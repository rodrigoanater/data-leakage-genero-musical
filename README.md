# Código do experimento

Código do Trabalho de Conclusão de Curso *Efeito do data leakage por artista e álbum na avaliação de
classificadores de gênero musical* (Engenharia de Computação, UTFPR), publicado como referência do
Apêndice A do trabalho. Os arquivos são os mesmos que produziram os resultados do trabalho.

## Arquivos

| Arquivo | Papel |
|---|---|
| `fma_small.py` | Recortes do FMA: catálogo, leitura de `features.csv` em blocos, cache e seleção por família de descritores |
| `triagem_fma.py` | Funções de normalização de artista e leitura de listas de gênero que o `fma_small.py` importa |
| `dataset.py` | Junta com a base de dados: `load_dataset()` |
| `particao.py` | Partição agrupada por artista ou álbum e checagens de validade |
| `pipeline.py` | `Pipeline` (padronização, redução de dimensão, SVM) e grade de busca |
| `metricas.py` | Métricas a partir da matriz de confusão |
| `experimento_svm.py` | Execução de uma configuração: partição, busca, avaliação única no teste |
| `agregar_varredura.py` | Agregação dos registros de execução em resumo |
| `figura_curva.py`, `figura_svm.py` | Geração das figuras |
| `requirements.txt` | Versões exatas do ambiente executado (Python 3.14.3) |

## Ambiente

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Dados

O `features.csv` do FMA não é redistribuído aqui. Baixe o `fma_metadata` e o subconjunto `small` em
<https://github.com/mdeff/fma> e coloque em `dados/fma/fma_metadata`. O cache derivado é gravado em
`dados/fma-features-518.parquet`.

## Execução

Os módulos assumem estes diretórios relativos à raiz do repositório: `dados/`, `tabelas/` e `figuras/`.

Varredura principal (7 recortes, 3 vias de agrupamento, 5 sementes):

```bash
for recorte in top8 sub24 ctrl-top ctrl-sub depth1 depth2 depth3; do
  for semente in 1 2 3 4 5; do
    for via in nenhum artista album; do
      python experimento_svm.py --dataset fma-small \
        --recorte "$recorte" --random-state "$semente" --agrupamento "$via" \
        --n-jobs 8 --saida "tabelas/varredura/${recorte}-${via}-s${semente}.json"
    done
  done
done

python agregar_varredura.py --saida tabelas/varredura-resumo.json
```

Experimento por família de descritores:

```bash
for semente in 1 2 3 4 5; do
  for familia in timbre tonal todas; do
    for via in nenhum artista; do
      python experimento_svm.py --dataset fma-small \
        --random-state "$semente" --agrupamento "$via" --familias "$familia" \
        --n-jobs 8 \
        --saida "tabelas/familias/fam-${familia}-${via}-s${semente}.json"
    done
  done
done

python agregar_varredura.py \
  --diretorio tabelas/familias --saida tabelas/familias-resumo.json
```

Sorteios de equalização:

```bash
for amostragem in 1 2 3 4; do
  for recorte in ctrl-top ctrl-sub depth1 depth2 depth3; do
    for semente in 1 2 3 4 5; do
      for via in nenhum artista album; do
        python experimento_svm.py --dataset fma-small \
          --recorte "$recorte" --random-state "$semente" --agrupamento "$via" \
          --semente-equalizacao "$amostragem" --n-jobs 8 \
          --saida "tabelas/equalizacao/e${amostragem}/${recorte}-${via}-s${semente}.json"
      done
    done
  done
  python agregar_varredura.py --diretorio "tabelas/equalizacao/e${amostragem}" \
    --saida "tabelas/equalizacao/e${amostragem}-resumo.json"
done
```

Figuras:

```bash
python figura_curva.py
python figura_svm.py
```
