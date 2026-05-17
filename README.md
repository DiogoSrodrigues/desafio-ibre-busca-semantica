# Motor de Busca Semântico — Notícias Econômicas

**Desafio Técnico — Estágio em Ciência de Dados | FGV IBRE**

Mini motor de busca semântico aplicado a um corpus de notícias econômicas brasileiras. Dado uma consulta em linguagem natural, o sistema recupera os artigos mais relevantes usando representações vetoriais densas e similaridade de cosseno.

---

## Sumário

- [Objetivo](#objetivo)
- [Pipeline](#pipeline)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Bibliotecas Utilizadas](#bibliotecas-utilizadas)
- [Modelo de Embeddings](#modelo-de-embeddings)
- [Como Executar](#como-executar)
- [Exemplos de Saída](#exemplos-de-saída)
- [Melhorias Futuras](#melhorias-futuras)

---

## Objetivo

O FGV IBRE produz dezenas de notas técnicas e notícias econômicas por mês. Este projeto demonstra como é possível construir um sistema de recuperação de informação semântica sobre esse corpus — permitindo que um analista faça perguntas em linguagem natural e obtenha os artigos mais relevantes, mesmo que os termos exatos da consulta não apareçam nos textos.

---

## Pipeline

```
noticias_brutas.json
        │
        ▼
┌─────────────────────────┐
│  Etapa 1: Limpeza       │  src/cleaner.py
│  - Remove tags HTML     │
│  - Decodifica entidades │
│  - Remove timestamps    │
│  - Normaliza espaços    │
└─────────────────────────┘
        │
        ▼
outputs/noticias_limpas.json
        │
        ▼
┌─────────────────────────┐
│  Etapa 2: Embeddings    │  src/embeddings.py
│  - Carrega modelo       │
│  - Encode título+texto  │
│  - Normaliza vetores    │
└─────────────────────────┘
        │
        ▼
outputs/embeddings.npz
        │
        ▼
┌─────────────────────────┐
│  Etapa 3: Busca         │  src/search.py
│  - Encode da query      │
│  - Cosine similarity    │
│  - Ranking top-k        │
└─────────────────────────┘
        │
        ▼
Resultados no terminal
```

### Etapa 1 — Limpeza de Texto (`src/cleaner.py`)

O campo `texto` dos artigos brutos contém diversas impurezas. A limpeza é aplicada nesta ordem:

1. **Decodificação de entidades HTML** — `html.unescape()` converte `&eacute;` → `é`, `&ccedil;` → `ç`, `&amp;` → `&`, etc.
2. **Remoção de tags HTML** — BeautifulSoup extrai o texto puro, substituindo `<br>` por espaço para preservar separação entre palavras.
3. **Segunda decodificação** — captura entidades aninhadas dentro de atributos HTML.
4. **Remoção de timestamps** — regex remove padrões como `Publicado em: 02/08/2023 às 20h15`, `30/08/2023 — FGV IBRE`, `07/08/2023`, etc.
5. **Remoção de URLs** — remove links que ficam soltos após a remoção das tags âncora.
6. **Normalização de espaços** — espaços múltiplos → um, linhas em branco consecutivas → uma.

Artigos com menos de 10 palavras após a limpeza são marcados com `conteudo_suficiente: false` (caso extremo: artigo id=18, "Nota curta").

### Etapa 2 — Embeddings (`src/embeddings.py`)

Cada artigo é representado como `"<titulo>. <texto_limpo>"` — o título é incluído porque sintetiza o tema do artigo de forma densa. O modelo `sentence-transformers` converte esse texto em um vetor de 384 dimensões. Os vetores são normalizados (norma L2 = 1) para que a similaridade de cosseno se reduza a um produto escalar eficiente.

Os embeddings são salvos em `outputs/embeddings.npz` junto com os IDs dos artigos, garantindo correspondência correta ao carregar.

### Etapa 3 — Busca Semântica (`src/search.py`)

A consulta do usuário passa pelo mesmo processo de encoding. A similaridade de cosseno é calculada entre o vetor da query e todos os vetores do corpus em uma única operação matricial (`corpus_embeddings @ query_embedding`). Os artigos são então ranqueados do mais ao menos similar.

---

## Estrutura do Projeto

```
desafio-ibre-busca-semantica/
│
├── src/
│   ├── __init__.py
│   ├── cleaner.py        # Etapa 1: limpeza de texto
│   ├── embeddings.py     # Etapa 2: geração de embeddings
│   └── search.py         # Etapa 3: busca semântica
│
├── data/
│   └── noticias_brutas.json   # Dados originais do desafio
│
├── outputs/
│   ├── noticias_limpas.json   # Gerado pela Etapa 1
│   ├── embeddings.npz         # Gerado pela Etapa 2 (não incluso no Git)
│   └── demo_output.txt        # Exemplo de saída das queries de validação
│
├── main.py               # Pipeline completo + CLI
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Bibliotecas Utilizadas

| Biblioteca | Versão mín. | Função |
|---|---|---|
| `sentence-transformers` | 2.7.0 | Encoding de sentenças com modelos pré-treinados |
| `numpy` | 1.24.0 | Operações matriciais para cálculo de similaridade |
| `beautifulsoup4` | 4.12.0 | Parsing e extração de texto de HTML |

Todas são amplamente adotadas, estáveis e com boa documentação. Não há dependências desnecessárias.

---

## Modelo de Embeddings

**Modelo escolhido:** `paraphrase-multilingual-MiniLM-L12-v2`

### Por que este modelo?

| Critério | Detalhe |
|---|---|
| **Multilíngue** | Suporta 50+ idiomas, incluindo português — sem necessidade de tradução |
| **Qualidade semântica** | Treinado especificamente para similaridade de parágrafos (tarefa de paráfrase) |
| **Tamanho compacto** | ~118 MB — roda bem em CPU sem GPU |
| **Velocidade** | Arquitetura MiniLM (12 camadas destiladas) — rápido para inferência |
| **Adoção** | Um dos modelos mais baixados do HuggingFace Hub para tarefas de recuperação |

Alternativas consideradas e descartadas:
- `all-MiniLM-L6-v2`: apenas inglês — não adequado para textos em português.
- `paraphrase-multilingual-mpnet-base-v2`: maior qualidade, mas ~420 MB e mais lento.
- `neuralmind/bert-base-portuguese-cased`: específico para PT-BR, mas sem fine-tuning para similaridade semântica.

Para produção com maior volume de dados, o `paraphrase-multilingual-mpnet-base-v2` seria uma evolução natural.

---

## Como Executar

### 1. Clone o repositório

```bash
git clone https://github.com/<seu-usuario>/desafio-ibre-busca-semantica.git
cd desafio-ibre-busca-semantica
```

### 2. Crie um ambiente virtual (recomendado)

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

> Na primeira execução, o modelo (~118 MB) será baixado automaticamente do HuggingFace Hub e cacheado localmente.

### 4. Execute

**Rodar o pipeline completo + queries de demonstração:**
```bash
python main.py --demo
```

**Busca com query personalizada:**
```bash
python main.py --query "mudanças na taxa de juros"
```

**Modo interativo (digitar várias queries):**
```bash
python main.py --interactive
```

**Pular a geração de embeddings (se já foram gerados):**
```bash
python main.py --query "inflação" --skip-pipeline
```

**Apenas gerar os artefatos (sem busca):**
```bash
python main.py --only-pipeline
```

**Controlar o número de resultados:**
```bash
python main.py --query "câmbio e dólar" --top-k 3
```

---

## Exemplos de Saída

Abaixo, os resultados das três queries de validação do desafio. O arquivo completo está em `outputs/demo_output.txt`.

```
======================================================================
  🔍 Consulta: "mudanças na taxa de juros"
======================================================================

  #1  Score: 0.8412  [████████████████████]
  ──────────────────────────────────────────────────────────────────────
  📰 Copom inicia ciclo de corte e reduz Selic para 13,25%
  📅 2023-08-02  |  🏛  Valor Econômico

  Em movimento amplamente esperado pelo mercado financeiro, o Copom reduziu
  a taxa Selic em 0,50 ponto percentual...

  #2  Score: 0.8089  [████████████████████]
  ──────────────────────────────────────────────────────────────────────
  📰 Copom mantém Selic em 13,75% ao ano pela quarta reunião consecutiva
  📅 2023-08-02  |  🏛  Banco Central do Brasil
  ...

  #3  Score: 0.7741  [███████████████████░]
  ──────────────────────────────────────────────────────────────────────
  📰 Selic deve recuar a 9% até o fim de 2024, projetam economistas
  📅 2023-08-15  |  🏛  Banco Central do Brasil
  ...
```

> **Nota sobre os scores:** Com `sentence-transformers` e embeddings normalizados, os scores de cosseno ficam tipicamente entre 0.3 e 0.9. Scores acima de 0.7 indicam alta similaridade semântica.

### Avaliação Qualitativa dos Resultados

- **"mudanças na taxa de juros"** → recupera corretamente artigos sobre Copom, Selic e política monetária, mesmo que a query não use as palavras exatas dos títulos.
- **"mercado de trabalho e desemprego"** → prioriza artigos sobre PNAD, taxa de desemprego geral e juvenil, além do artigo sobre serviços (que menciona o impacto da melhora do emprego no consumo).
- **"inflação e preços ao consumidor"** → retorna IPCA, IGP-M e IPA como primeiros resultados — a busca semântica distingue corretamente artigos de preços ao consumidor de artigos sobre câmbio ou PIB.

A principal vantagem sobre busca por palavras-chave: consultas como `"custo de vida"` ou `"aperto monetário"` também encontrariam os artigos corretos, mesmo sem essas expressões aparecerem nos textos.

---

## Melhorias Futuras

| Melhoria | Impacto | Complexidade |
|---|---|---|
| Usar `paraphrase-multilingual-mpnet-base-v2` | Melhor qualidade semântica | Baixa |
| Indexação com FAISS | Escalabilidade para grandes corpora | Média |
| Re-ranking com cross-encoder | Maior precisão nos top resultados | Média |
| Interface web simples (Flask/Streamlit) | Melhor experiência de uso | Média |
| Pré-processamento de stopwords em PT-BR | Redução de ruído nos embeddings | Baixa |
| Busca híbrida (semântica + BM25) | Melhor cobertura para termos raros | Alta |

---

*Desenvolvido como parte do processo seletivo para Estágio em Ciência de Dados — FGV IBRE.*
