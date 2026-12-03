# Sistema de Recomendação de Filmes com KNN

Sistema de recomendação de filmes baseado em conteúdo, desenvolvido em Python com o algoritmo **K-Nearest Neighbors (KNN)**. Dado o título de um filme, o programa devolve os filmes mais parecidos com ele, considerando gêneros, nota, quantidade de votos, popularidade, duração e ano de lançamento.

---

## Sumário

- [Sobre o projeto](#-sobre-o-projeto)
- [Como funciona](#-como-funciona)
- [Dataset](#-dataset)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Tecnologias](#-tecnologias)
- [Pré-processamento](#-pré-processamento)
- [Resultados](#-resultados)
- [Como executar](#-como-executar)
- [Exemplo de uso](#-exemplo-de-uso)

---

## Sobre o projeto

Com catálogos de milhares de filmes, escolher o que assistir é difícil. Este projeto implementa um sistema de **filtragem baseada em conteúdo**: ele não usa o histórico de usuários, apenas as características dos próprios filmes para encontrar os mais semelhantes.

**O que o projeto faz:**

- analisa e trata uma base real de filmes (nulos, duplicados, outliers e valores incoerentes);
- transforma as características dos filmes em números adequados ao KNN (codificação de gêneros e escalonamento);
- treina o modelo e disponibiliza a função `recomendar()`;
- avalia as recomendações com uma métrica (índice de Jaccard entre os gêneros) e compara valores de K, métricas de distância e pesos para os gêneros.

---

## Como funciona

Cada filme é representado como um **ponto** em um espaço de características. Filmes parecidos ficam próximos; filmes diferentes ficam distantes.

Para recomendar, o KNN:

1. pega o filme escolhido pelo usuário;
2. calcula a **distância** dele até todos os outros filmes;
3. devolve os **K filmes mais próximos**.

Cada filme é descrito por **25 variáveis**:

| Grupo | Variáveis |
|---|---|
| Gêneros (20 colunas com 0 ou 1) | Drama, Comedy, Thriller, Action, Romance, Adventure, Crime, Horror, Science Fiction, Family, Fantasy, Mystery, Animation, History, Music, War, Documentary, Western, TV Movie, Foreign |
| Numéricas (5 colunas padronizadas) | nota, votos (log), popularidade (log), duração e ano |

---

## Dataset

- **Fonte:** [The Movies Dataset (Kaggle)](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
- **Arquivo utilizado:** `movies_metadata.csv`
- **Colunas usadas:** `id`, `title`, `genres`, `vote_average`, `vote_count`, `popularity`, `runtime`, `release_date`, `status`

---

## Estrutura do projeto

```
recomendacao_filmes/
├── csvs/
│   ├── movies_metadata.csv          # dataset original (Kaggle)
│   └── filmes_tratado.csv           # dataset após a limpeza
├── dados_processados/
│   ├── filmes_previsores.pkl        # matriz de características (9106 x 25)
│   └── filmes_tabela.pkl            # tabela com título, ano, gêneros e nota
├── modelo/
│   ├── modelo_knn.pkl               # modelo KNN treinado
│   └── treinamentoModelo_KNN.ipynb  # treinamento, função recomendar e avaliação
├── notebooks/
│   └── analiseDados.ipynb           # análise, limpeza e pré-processamento
├── requirements.txt
└── README.md
```

---

## Tecnologias

- **Python 3.11**
- **pandas** e **NumPy**: manipulação dos dados
- **scikit-learn**: `NearestNeighbors`, `StandardScaler` e `MultiLabelBinarizer`
- **matplotlib**, **seaborn** e **plotly**: gráficos
- **Jupyter Notebook**: desenvolvimento e documentação
- **pickle**: salvar os dados tratados e o modelo

---

## Pré-processamento

O dataset original possui diversos problemas, tratados no notebook `analiseDados.ipynb`:

| Etapa | Filmes restantes |
|---|---|
| Base original | 45.466 |
| Seleção das colunas e remoção de nulos | 45.054 |
| Remoção de duplicados (pelo `id`) | 45.024 |
| Apenas filmes com status *Released* | 44.667 |
| Apenas filmes com 50 votos ou mais | 9.129 |
| Remoção de filmes com mais de 300 minutos | 9.111 |
| Remoção de filmes sem gênero | **9.106** |

**Decisões principais:**

- **Corte de 50 votos:** a nota de um filme com poucos votos não é confiável.
- **Duração igual a 0:** é dado faltante disfarçado de número; foi substituída pela média.
- **Votos e popularidade:** possuem poucos valores muito altos (blockbusters). Por serem filmes reais, não foram removidos; aplicou-se `log1p` para reduzir a escala.
- **Gêneros:** o texto da coluna foi convertido em lista e depois em colunas 0/1 (`MultiLabelBinarizer`), pois um filme pode ter vários gêneros.
- **Escalonamento:** variáveis numéricas padronizadas com `StandardScaler`, para que nenhuma domine o cálculo da distância.
- Colunas `budget` e `revenue` foram descartadas (~80% de zeros, que significam dado não informado).

---

## Resultados

### Exemplos de recomendação (K = 5, distância euclidiana)

| Filme escolhido | Recomendações |
|---|---|
| Toy Story (1995) | Monsters, Inc. · Toy Story 2 · Ice Age · Toy Story 3 · Finding Nemo |
| The Matrix (1999) | Edge of Tomorrow · Terminator 2 · Iron Man · Avengers: Age of Ultron · The Hunger Games: Catching Fire |
| The Godfather (1972) | The Godfather: Part II · The Shawshank Redemption · One Flew Over the Cuckoo's Nest · Schindler's List · The Green Mile |

### Avaliação quantitativa

A qualidade foi medida pela **semelhança de gêneros** (índice de Jaccard) entre o filme escolhido e os recomendados, em **500 filmes sorteados** (semente 42), comparada a um sorteio aleatório.

| Modelo | Semelhança de gêneros |
|---|---|
| Recomendação aleatória (baseline) | 0,166 |
| **KNN (K = 5, euclidiana)** | **0,854** |

### Comparação de K e métrica de distância

| Métrica | K = 5 | K = 10 | K = 20 |
|---|---|---|---|
| Euclidiana | 0,854 | 0,814 | 0,765 |
| Cosseno | 0,862 | 0,821 | 0,773 |

A semelhança diminui conforme K aumenta, pois é preciso buscar filmes cada vez mais distantes. As duas métricas tiveram desempenho muito próximo.

### Experimento: peso dos gêneros (K = 10)

| Peso dos gêneros | Semelhança de gêneros |
|---|---|
| 1 (original) | 0,814 |
| 2 | 0,928 |
| 3 | 0,954 |

> A semelhança sobe porque a métrica mede apenas gêneros, e eles passaram a pesar mais na distância. Isso não significa, por si só, que o modelo ficou melhor: nota, ano e popularidade passam a importar menos. Por isso as recomendações também foram analisadas manualmente.

---

## Como executar

### 1. Clonar o repositório

```bash
git clone https://github.com/Gabrielli-B/KNN---Recomenda-o-de-filmes.git
cd KNN---Recomenda-o-de-filmes
```

### 2. Criar o ambiente virtual e instalar as dependências

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Conferir o dataset

O arquivo `csvs/movies_metadata.csv` deve estar na pasta `csvs/`. Se não estiver, baixe-o no [Kaggle](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) e coloque nessa pasta.

### 4. Executar os notebooks, nesta ordem

1. `notebooks/analiseDados.ipynb`: analisa e trata os dados e gera `csvs/filmes_tratado.csv` e os arquivos de `dados_processados/`.
2. `modelo/treinamentoModelo_KNN.ipynb`: treina o KNN, define a função `recomendar()`, avalia e salva `modelo/modelo_knn.pkl`.

> **Observação:** os caminhos dos arquivos nos notebooks são relativos à pasta do próprio notebook. Se o `modelo_knn.pkl` der erro ao carregar, pode ser diferença de versão do scikit-learn: basta rodar o notebook de treinamento novamente.

---

## Exemplo de uso

Dentro do notebook `treinamentoModelo_KNN.ipynb`:

```python
recomendar('Toy Story')
```

Saída:

```
Porque você gostou de: Toy Story (1995) - ['Animation', 'Comedy', 'Family']

            title  year                                 generos  vote_average  distancia
   Monsters, Inc.  2001             [Animation, Comedy, Family]           7.5       0.75
      Toy Story 2  1999             [Animation, Comedy, Family]           7.3       0.88
          Ice Age  2002  [Animation, Comedy, Family, Adventure]           7.1       1.39
      Toy Story 3  2010             [Animation, Family, Comedy]           7.6       1.41
     Finding Nemo  2003                     [Animation, Family]           7.6       1.42
```

A função aceita parâmetros opcionais e trata casos especiais:

```python
recomendar('Frozen', ano=2013)   # há dois filmes "Frozen": escolhe pelo ano
recomendar('Matrix', n=10)       # título incompleto: sugere títulos parecidos
```

- **Título incompleto ou inexistente:** a função sugere títulos parecidos.
- **Títulos repetidos:** usa o filme mais votado, ou o do `ano` informado.
- **Importante:** os títulos da base estão em inglês.

---

