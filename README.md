# cinema-script-tools

Ferramentas de análise de roteiros e licitações com LLM local.
Desenvolvido para rodar no Mac Studio M1 16GB via Ollama — sem vazamento de dados.

## Projetos

### 1. Script Analyzer (Cinema)
Análise de roteiros cinematográficos em PDF:
- Extração de personagens e cenas
- Grafo de relacionamentos entre personagens
- Centralidade de personagens (betweenness, closeness, eigenvector)
- Contagem de elenco por cena

Baseado em [Script-Analyzer](https://github.com/PCJohn/Script-Analyzer), adaptado para Python 3.

### 2. RAG Licitações
Pipeline RAG para consulta e geração de editais de licitação:
- Parsing de PDFs com pdfplumber
- Embeddings com BAAI/bge-m3
- Busca vetorial com ChromaDB
- Resposta via Ollama (LLM local)

## Stack

- Python 3.10+
- Ollama + Mistral 7B / Qwen 2.5 14B
- NetworkX, matplotlib, nltk, scikit-learn
- ChromaDB, sentence-transformers
- pdfplumber

## Instalação

```bash
pip install networkx matplotlib numpy nltk scikit-learn \
            chromadb sentence-transformers pdfplumber requests
```

## Uso — Script Analyzer

```python
import script_analyzer.script_reader as sr
import script_analyzer.script_manager as sm
import script_analyzer.scene_extractor as se

reader = sr.Reader()
scene_finder = se.Scene_Extractor('script_analyzer/tfidf_model1.pkl')

scripts = sm.load_scripts('scripts_clean/', count=1, name='MeuRoteiro.txt')
for name, script in scripts:
    reader.show_all_and_main_char(script, F=1, centrality_type='betweenness')
    scene_finder.main_scenes(script, 5)
```

## Uso — RAG Licitações

Ver `licitacoes/rag_licitacoes_colab.py` — notebook pronto para Google Colab.
