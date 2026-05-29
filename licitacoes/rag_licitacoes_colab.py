# ============================================================
# RAG para Editais de Licitação — Notebook Colab
# Mac Studio M1 / Google Colab
# ============================================================
# Cole cada bloco numa célula separada do Colab
# ============================================================


# ── CÉLULA 1: Instalar dependências ──────────────────────────
# !pip install pdfplumber chromadb sentence-transformers requests


# ── CÉLULA 2: Instalar e iniciar Ollama ──────────────────────
# (pula essa célula se quiser testar só o RAG sem LLM)
#
# !curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > ollama.log 2>&1 &
# import time; time.sleep(5)  # aguarda o servidor subir
# !ollama pull mistral:7b-instruct-q4_K_M


# ── CÉLULA 3: Carregar PDF ───────────────────────────────────
import pdfplumber
import requests
import io


def carregar_pdf_url(url: str) -> io.BytesIO:
    """Baixa um PDF público pela URL."""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return io.BytesIO(resp.content)


def carregar_pdf_upload():
    """Faz upload de um arquivo PDF no Colab."""
    from google.colab import files
    uploaded = files.upload()
    nome = list(uploaded.keys())[0]
    print(f"Arquivo carregado: {nome}")
    return io.BytesIO(uploaded[nome])


# ── CÉLULA 4: Extrair texto do edital ───────────────────────
def extrair_paginas(fonte_pdf) -> list[dict]:
    """Extrai texto de cada página preservando numeração."""
    paginas = []
    with pdfplumber.open(fonte_pdf) as pdf:
        for i, pagina in enumerate(pdf.pages):
            texto = pagina.extract_text()
            if texto and texto.strip():
                paginas.append({"pagina": i + 1, "texto": texto.strip()})
    print(f"Total de páginas extraídas: {len(paginas)}")
    return paginas


# ── CÉLULA 5: Chunking inteligente ──────────────────────────
import re


# Padrões comuns em editais brasileiros
SECOES = re.compile(
    r"(?m)^("
    r"CLÁUSULA\s+\w+|"
    r"SEÇÃO\s+\w+|"
    r"CAPÍTULO\s+\w+|"
    r"\d{1,2}\s*[-–.]\s*[A-ZÀ-Ú]{4,}|"  # ex: "1 - DO OBJETO"
    r"DO OBJETO|DA HABILITAÇÃO|DO PRAZO|DO VALOR|"
    r"DAS DISPOSIÇÕES|DA PROPOSTA|DO CONTRATO|"
    r"DAS PENALIDADES|DO PAGAMENTO"
    r")"
)


def chunkar_edital(paginas: list[dict], tamanho: int = 800, overlap: int = 150) -> list[dict]:
    """
    Divide o edital em chunks com overlap.
    Tenta respeitar quebras de seção quando possível.
    """
    texto_completo = "\n\n".join(p["texto"] for p in paginas)

    # Divide nas seções identificadas
    partes = SECOES.split(texto_completo)

    chunks = []
    buffer = ""
    for parte in partes:
        buffer += " " + parte
        palavras = buffer.split()
        while len(palavras) >= tamanho:
            chunk_texto = " ".join(palavras[:tamanho])
            chunks.append({"texto": chunk_texto})
            palavras = palavras[tamanho - overlap:]
        buffer = " ".join(palavras)

    if buffer.strip():
        chunks.append({"texto": buffer.strip()})

    print(f"Total de chunks gerados: {len(chunks)}")
    return chunks


# ── CÉLULA 6: Embeddings + ChromaDB ─────────────────────────
from sentence_transformers import SentenceTransformer
import chromadb


# BAAI/bge-m3 — multilíngue, excelente para português jurídico
MODELO_EMBEDDING = "BAAI/bge-m3"

print(f"Carregando modelo de embedding: {MODELO_EMBEDDING}")
modelo_emb = SentenceTransformer(MODELO_EMBEDDING)

chroma_client = chromadb.Client()

def indexar_edital(chunks: list[dict], edital_id: str = "edital_001"):
    """Gera embeddings e armazena no ChromaDB."""
    try:
        chroma_client.delete_collection(edital_id)
    except Exception:
        pass

    colecao = chroma_client.create_collection(edital_id)

    textos = [c["texto"] for c in chunks]
    print("Gerando embeddings... (pode demorar alguns minutos)")
    embeddings = modelo_emb.encode(textos, show_progress_bar=True, batch_size=16)

    colecao.add(
        embeddings=embeddings.tolist(),
        documents=textos,
        ids=[f"{edital_id}_chunk_{i}" for i in range(len(textos))],
        metadatas=[{"edital_id": edital_id, "chunk_idx": i} for i in range(len(textos))],
    )
    print(f"Indexação concluída: {len(textos)} chunks no ChromaDB.")
    return colecao


# ── CÉLULA 7: Recuperação + LLM ─────────────────────────────
import json


def recuperar(colecao, pergunta: str, n: int = 4) -> list[str]:
    """Busca os chunks mais relevantes para a pergunta."""
    emb_pergunta = modelo_emb.encode([pergunta])[0].tolist()
    resultado = colecao.query(query_embeddings=[emb_pergunta], n_results=n)
    return resultado["documents"][0]


PROMPT_TEMPLATE = """Você é um especialista em licitações públicas brasileiras (Lei 14.133/2021 e Lei 8.666/93).

Responda a pergunta baseando-se SOMENTE no trecho do edital fornecido abaixo.
Se a informação não estiver no trecho, responda: "Não encontrei essa informação no edital."
Seja direto e objetivo. Cite o trecho relevante quando possível.

--- TRECHO DO EDITAL ---
{contexto}
--- FIM DO TRECHO ---

PERGUNTA: {pergunta}

RESPOSTA:"""


def perguntar_ollama(pergunta: str, chunks: list[str], modelo: str = "mistral:7b-instruct-q4_K_M") -> str:
    """Envia pergunta + contexto para o Ollama local."""
    contexto = "\n\n---\n\n".join(chunks)
    prompt = PROMPT_TEMPLATE.format(contexto=contexto, pergunta=pergunta)

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": modelo, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def consultar_edital(colecao, pergunta: str, usar_llm: bool = True) -> str:
    """Pipeline completo: recupera chunks relevantes e gera resposta."""
    print(f"\nPergunta: {pergunta}")
    print("-" * 60)

    chunks = recuperar(colecao, pergunta)

    if not usar_llm:
        # Modo sem LLM — mostra só os trechos recuperados
        print("Trechos mais relevantes encontrados:\n")
        for i, chunk in enumerate(chunks, 1):
            print(f"[{i}] {chunk[:300]}...\n")
        return ""

    resposta = perguntar_ollama(pergunta, chunks)
    print(f"Resposta:\n{resposta}\n")
    return resposta


# ── CÉLULA 8: Executar pipeline completo ────────────────────
#
# OPÇÃO A — PDF por URL pública:
# fonte = carregar_pdf_url("URL_DO_EDITAL_AQUI")
#
# OPÇÃO B — Upload manual no Colab:
# fonte = carregar_pdf_upload()
#
# paginas = extrair_paginas(fonte)
# chunks  = chunkar_edital(paginas)
# colecao = indexar_edital(chunks, edital_id="edital_teste")


# ── CÉLULA 9: Fazer perguntas ────────────────────────────────
#
# Exemplos de perguntas úteis para editais:
#
# consultar_edital(colecao, "Qual é o objeto desta licitação?")
# consultar_edital(colecao, "Qual o valor estimado do contrato?")
# consultar_edital(colecao, "Qual a data de abertura das propostas?")
# consultar_edital(colecao, "Quais documentos são exigidos para habilitação jurídica?")
# consultar_edital(colecao, "Qual a modalidade de licitação?")
# consultar_edital(colecao, "Quais são as penalidades previstas?")
# consultar_edital(colecao, "Qual o prazo de execução do contrato?")
#
# Para testar SEM Ollama (só recuperação):
# consultar_edital(colecao, "Qual o objeto da licitação?", usar_llm=False)
