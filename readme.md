# Assistente Multimodal de Vendas de Carros

Este projeto é um assistente de chatbot avançado projetado para ajudar os usuários a encontrar carros em um banco de dados vetorial. Ele combina o poder dos LLMs (Google Gemini) com a busca por similaridade de imagem/texto (CLIP) e um banco de dados vetorial (Pinecone).

A interface é construída com Streamlit.

## Funcionalidades Principais

* **Interface de Chat:** Os usuários interagem com o assistente através de um chat em Streamlit.
* **Processamento de Linguagem Natural (LLM):** O Google Gemini é usado para entender a intenção do usuário, manter o contexto da conversa e agir como um "cérebro" (consultor de vendas).
* **Function Calling:** O Gemini não responde apenas texto; ele pode invocar funções Python locais (`buscar_veiculos`, `mostrar_imagem`) para interagir com o banco de dados.
* **Busca Vetorial Multimodal:**
    * **CLIP:** O modelo CLIP da OpenAI é usado para gerar *embeddings* (vetores) tanto para as imagens no banco de dados quanto para as *consultas de texto* do usuário ("sedã azul esportivo").
    * **Pinecone:** Atua como o banco de dados vetorial que armazena os vetores das imagens e permite a busca por similaridade em alta velocidade.
* **Exibição de Imagens:** As imagens relevantes encontradas no banco de dados são exibidas diretamente na interface do chat.

## Estrutura do Projeto

* **`app_streamlit.py`**: O aplicativo principal do Streamlit. Controla a interface, o estado do chat e o fluxo de chamadas de função.
* **`src/insert_files.py`**: Um script utilitário (executado separadamente) para carregar imagens, gerar seus *embeddings* CLIP e inseri-los no índice Pinecone.
* **`src/search.py`**: (Script de teste original) Contém lógica para testar a busca de embeddings.
* **`app.py`**: (Versão original) A versão de console do aplicativo de chat.
* **`.env`**: Armazena as chaves de API necessárias (GOOGLE_API_KEY, PINECONE_API_KEY).
* **`requirements.txt`**: Lista as dependências do Python.
* **`images/`**: Contém as imagens de exemplo.

## Como Executar

### 1. Pré-requisitos (Setup)

**a. Criar Ambiente Virtual (Recomendado):**
É altamente recomendável usar um ambiente virtual (`.venv`) para isolar as dependências do projeto. Isso corresponde ao seu arquivo `.gitignore`.

```bash
# Crie o ambiente virtual
python -m venv .venv

# Ative o ambiente (Windows)
.\.venv\Scripts\activate

# Ative o ambiente (Linux/macOS)
source .venv/bin/activate