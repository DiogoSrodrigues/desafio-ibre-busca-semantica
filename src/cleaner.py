"""
cleaner.py
----------
Etapa 1: Limpeza e normalização dos textos brutos.

Trata os seguintes problemas presentes no campo 'texto':
- Tags HTML (ex: <p>, <strong>, <br/>, <a href=...>)
- Entidades HTML (ex: &amp;, &nbsp;, &eacute;, &ccedil;)
- Timestamps e metadados embutidos (ex: "Publicado em: 02/08/2023 às 20h15")
- Múltiplas quebras de linha consecutivas
- Espaços em excesso entre palavras
- Artigos com conteúdo mínimo (casos extremos)
"""

import re
import html
import json
import logging
from pathlib import Path
from typing import Optional

# BeautifulSoup para parsing de HTML estruturado
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Padrões de timestamps/metadados comuns nos textos brutos
_TIMESTAMP_PATTERNS = [
    # "Publicado em: 02/08/2023 às 20h15", "Publicado em: 09/08/2023 às 09h00"
    r"Publicado\s+em:\s*\d{2}/\d{2}/\d{4}(?:\s+[àa]s\s+\d{2}h\d{2})?",
    # "30/08/2023 — FGV IBRE", "25/08/2023 — Nota à Imprensa"
    # Nota: [-—] com hífen PRIMEIRO evita erro de range no regex
    r"\d{2}/\d{2}/\d{4}\s*[-—]\s*[^\n]+",
    # "23/08/2023 - 18h45 | Mercados", "07/08/2023"
    r"\d{2}/\d{2}/\d{4}(?:\s*[-—]\s*\d{2}h\d{2})?(?:\s*\|\s*\w+)?",
    # "05/09/2023"  (data isolada no início de linha)
    r"^\s*\d{2}/\d{2}/\d{4}\s*$",
    # "— Nota à Imprensa", "— FGV IBRE" (resíduos após remoção da data)
    r"^\s*[-—]\s*(?:Nota\s+[àa]\s+Imprensa|FGV\s+IBRE|Mercados)\s*$",
    # Qualquer linha que comece com traço/em-dash e só tenha palavras curtas (metadados)
    r"^\s*[-—]\s*\w[\w\s]{0,30}$",
]

# Regex compilada unindo todos os padrões
_TIMESTAMP_RE = re.compile(
    "|".join(_TIMESTAMP_PATTERNS),
    flags=re.IGNORECASE | re.MULTILINE,
)


_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,200}>")


def _remove_html_tags(text: str) -> str:
    """
    Remove tags HTML e retorna o texto puro.
    Usa BeautifulSoup apenas quando tags HTML estão presentes,
    evitando warnings desnecessários para textos já limpos.
    """
    if not _HTML_TAG_RE.search(text):
        return text
    soup = BeautifulSoup(text, "html.parser")
    # Substitui <br> por espaço para não colar palavras
    for br in soup.find_all("br"):
        br.replace_with(" ")
    return soup.get_text(separator=" ")


def _decode_html_entities(text: str) -> str:
    """Decodifica entidades HTML como &amp; → &, &eacute; → é, &ccedil; → ç."""
    return html.unescape(text)


def _remove_timestamps(text: str) -> str:
    """Remove timestamps e metadados embutidos no corpo do texto."""
    return _TIMESTAMP_RE.sub("", text)


def _remove_urls(text: str) -> str:
    """Remove URLs que ficam soltas após remoção das tags HTML."""
    url_re = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    return url_re.sub("", text)


def _normalize_whitespace(text: str) -> str:
    """
    Normaliza espaços e quebras de linha:
    - Múltiplas quebras de linha → uma única quebra
    - Múltiplos espaços → um único espaço
    - Remove espaços no início e fim de cada linha
    - Remove linhas completamente vazias após trim
    """
    # Normaliza espaços dentro das linhas
    lines = text.split("\n")
    lines = [re.sub(r" {2,}", " ", line).strip() for line in lines]

    # Remove linhas vazias consecutivas (mantém no máximo uma em branco)
    cleaned_lines = []
    prev_blank = False
    for line in lines:
        is_blank = line == ""
        if is_blank and prev_blank:
            continue
        cleaned_lines.append(line)
        prev_blank = is_blank

    return "\n".join(cleaned_lines).strip()


def clean_text(raw_text: str) -> str:
    """
    Pipeline completo de limpeza aplicado a um único texto.

    Ordem das operações:
    1. Decodificar entidades HTML (antes do parsing HTML para evitar dupla decodificação)
    2. Remover tags HTML com BeautifulSoup
    3. Decodificar entidades residuais (segunda passagem de segurança)
    4. Remover timestamps e metadados
    5. Remover URLs soltas
    6. Normalizar espaços e quebras de linha

    Returns
    -------
    str
        Texto limpo. Retorna string vazia se o conteúdo for insuficiente.
    """
    if not isinstance(raw_text, str):
        return ""

    text = raw_text

    # 1. Decodificação inicial de entidades (trata casos como &amp;amp;)
    text = _decode_html_entities(text)

    # 2. Remoção de tags HTML
    text = _remove_html_tags(text)

    # 3. Segunda passagem de decodificação (entidades que estavam dentro de atributos)
    text = _decode_html_entities(text)

    # 4. Remoção de timestamps e metadados
    text = _remove_timestamps(text)

    # 5. Remoção de URLs
    text = _remove_urls(text)

    # 6. Normalização de espaços e quebras de linha
    text = _normalize_whitespace(text)

    return text


def is_content_sufficient(text: str, min_words: int = 10) -> bool:
    """
    Verifica se o texto tem conteúdo suficiente para ser indexado.
    Artigos com menos de `min_words` palavras são considerados insuficientes.
    """
    word_count = len(text.split())
    return word_count >= min_words


def clean_articles(articles: list[dict]) -> list[dict]:
    """
    Aplica a limpeza a todos os artigos e adiciona metadados de qualidade.

    Parameters
    ----------
    articles : list[dict]
        Lista de artigos brutos com campos: id, titulo, texto, data, fonte.

    Returns
    -------
    list[dict]
        Lista de artigos com campo 'texto_limpo' adicionado e flag 'conteudo_suficiente'.
    """
    cleaned = []
    stats = {"total": len(articles), "suficientes": 0, "insuficientes": 0}

    for article in articles:
        raw_text = article.get("texto", "")
        clean = clean_text(raw_text)
        sufficient = is_content_sufficient(clean)

        cleaned_article = {
            "id": article["id"],
            "titulo": article["titulo"],
            "data": article["data"],
            "fonte": article["fonte"],
            "texto_limpo": clean,
            "conteudo_suficiente": sufficient,
        }
        cleaned.append(cleaned_article)

        if sufficient:
            stats["suficientes"] += 1
        else:
            stats["insuficientes"] += 1
            logger.warning(
                f"Artigo id={article['id']} ('{article['titulo']}') "
                f"tem conteúdo insuficiente após limpeza: '{clean}'"
            )

    logger.info(
        f"Limpeza concluída — {stats['suficientes']}/{stats['total']} artigos "
        f"com conteúdo suficiente, {stats['insuficientes']} insuficientes."
    )
    return cleaned


def load_raw_articles(path: str) -> list[dict]:
    """Carrega os artigos brutos a partir de um arquivo JSON."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_cleaned_articles(articles: list[dict], path: str) -> None:
    """Salva os artigos limpos em um arquivo JSON formatado."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
    logger.info(f"Artigos limpos salvos em: {out_path}")
