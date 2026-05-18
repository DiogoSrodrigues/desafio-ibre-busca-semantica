"""
search.py
---------
Etapa 3: Motor de busca semântico por similaridade de cosseno.

Como funciona:
1. A consulta do usuário é convertida em embedding pelo mesmo modelo da Etapa 2.
2. Calcula-se a similaridade de cosseno entre o embedding da consulta e
   todos os embeddings do corpus.
3. Os artigos são ranqueados do mais ao menos similar.
4. Os top-k resultados são retornados com seus scores.

Por que similaridade de cosseno?
- Os embeddings foram normalizados na Etapa 2 (normalize_embeddings=True),
  portanto a similaridade de cosseno equivale ao produto escalar — operação
  muito eficiente com numpy.
- É robusta a variações no comprimento dos textos, focando na direção
  semântica do vetor, não na sua magnitude.
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


def cosine_similarity(query_embedding: np.ndarray, corpus_embeddings: np.ndarray) -> np.ndarray:
    """
    Calcula a similaridade de cosseno entre a query e todos os documentos.

    Como os embeddings foram normalizados (L2 norm = 1), o produto escalar
    é equivalente ao cosseno — evita a divisão pelas normas.

    Parameters
    ----------
    query_embedding : np.ndarray
        Vetor 1D da consulta, já normalizado.
    corpus_embeddings : np.ndarray
        Matriz (n_docs, dim) dos documentos, já normalizados.

    Returns
    -------
    np.ndarray
        Array 1D com scores de similaridade para cada documento.
    """
    return corpus_embeddings @ query_embedding


def search(
    query: str,
    model: SentenceTransformer,
    corpus_embeddings: np.ndarray,
    articles: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """
    Executa a busca semântica para uma consulta em texto livre.

    Parameters
    ----------
    query : str
        Consulta do usuário em linguagem natural.
    model : SentenceTransformer
        Modelo para encoder a query.
    corpus_embeddings : np.ndarray
        Embeddings do corpus (shape: n_artigos × dim).
    articles : list[dict]
        Lista de artigos limpos, na mesma ordem dos embeddings.
    top_k : int
        Número de resultados a retornar.

    Returns
    -------
    list[dict]
        Lista de resultados ordenados por relevância, com campos:
        rank, score, id, titulo, data, fonte, trecho.
    """
    # Encode da query com normalização (mesmo processo do corpus)
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Cálculo de similaridade contra todo o corpus — operação vetorizada
    scores = cosine_similarity(query_embedding, corpus_embeddings)

    # Ranqueamento: índices do mais ao menos similar
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        article = articles[idx]
        score = float(scores[idx])

        # Trecho: primeiros 200 caracteres do texto limpo para preview
        texto = article.get("texto_limpo", "")
        trecho = texto[:200].rstrip() + ("..." if len(texto) > 200 else "")

        results.append(
            {
                "rank": rank,
                "score": round(score, 4),
                "id": article["id"],
                "titulo": article["titulo"],
                "data": article["data"],
                "fonte": article["fonte"],
                "trecho": trecho,
                "conteudo_suficiente": article.get("conteudo_suficiente", True),
            }
        )

    return results


def format_results(query: str, results: list[dict]) -> str:
    """
    Formata os resultados de busca para exibição no terminal.

    Returns
    -------
    str
        Saída formatada pronta para print.
    """
    lines = []
    separator = "─" * 70

    lines.append(f"\n{'═' * 70}")
    lines.append(f"  🔍 Consulta: \"{query}\"")
    lines.append(f"{'═' * 70}")

    if not results:
        lines.append("  Nenhum resultado encontrado.")
        return "\n".join(lines)

    for r in results:
        score_bar = _score_bar(r["score"])
        lines.append(f"\n  #{r['rank']}  Score: {r['score']:.4f}  {score_bar}")
        lines.append(f"  {separator}")
        lines.append(f"  📰 {r['titulo']}")
        lines.append(f"  📅 {r['data']}  |  🏛  {r['fonte']}")
        if r.get("conteudo_suficiente") is False:
            lines.append(f"  ⚠️  Artigo com conteúdo mínimo")
        lines.append(f"\n  {r['trecho']}")

    lines.append(f"\n{'═' * 70}\n")
    return "\n".join(lines)


def _score_bar(score: float, width: int = 20) -> str:
    """Gera uma barra visual proporcional ao score (entre 0 e 1)."""
    filled = int(score * width)
    return f"[{'█' * filled}{'░' * (width - filled)}]"
