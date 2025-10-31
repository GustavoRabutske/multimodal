import os
import google.generativeai as genai
import google.generativeai.types as genai_types
from pinecone import Pinecone
from transformers import CLIPModel, CLIPProcessor
from dotenv import load_dotenv
import numpy as np
from PIL import Image


load_dotenv()
try:
    genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index('multimodal')
except Exception as e:
    print(f"Erro ao inicializar APIs: {e}")
    print("Verifique suas variáveis de ambiente (GOOGLE_API_KEY, PINECONE_API_KEY).")
    exit()


print("Carregando modelo CLIP (pode levar um momento)...")
try:
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    print("Modelo CLIP carregado com sucesso.")
except Exception as e:
    print(f"Erro ao carregar modelo CLIP: {e}")
    exit()


def search_image(query: str, top_k: int = 3) -> dict:
    print(f"\n[Debug] Gerando embedding para a query: '{query}'")
    try:
        top_k = int(top_k)
        inputs = clip_processor(text=query, return_tensors="pt", padding=True)
        outputs = clip_model.get_text_features(**inputs)
        embedding = outputs.cpu().detach().numpy()[0]
        embedding = embedding / np.linalg.norm(embedding)

        print("[Debug] Buscando no Pinecone...")
        results = index.query(
            vector=embedding.tolist(),
            top_k=top_k,
            include_metadata=True,
            namespace="images"
        )

        clean_results = []
        for match in results.get("matches", []):
            metadata = match.get("metadata", {})
            clean_results.append({
                "image_path": metadata.get("image_path", "N/A"),
                "description": metadata.get("description", "N/A"),
                "score": match.get("score", 0)
            })

        print(f"[Debug] Resultados da busca: {clean_results}")
        return {"result": clean_results}

    except Exception as e:
        print(f"Erro durante a busca no Pinecone: {e}")
        return {"result": []}


def _mostrar_imagem_impl(image_path: str) -> dict:
    """Exibe uma imagem localmente."""
    print(f"\n[Debug] Tentando mostrar a imagem: '{image_path}'")
    try:
        if not image_path or image_path == "N/A":
            return {"status": "erro", "mensagem": "Caminho inválido."}

        if os.path.exists(image_path):
            img = Image.open(image_path)
            img.show()
            print(f"[Debug] Imagem {image_path} mostrada com sucesso.")
            return {"status": "sucesso", "mensagem": f"Imagem {image_path} exibida."}
        else:
            print(f"[Debug] Caminho da imagem não encontrado: {image_path}")
            return {"status": "erro", "mensagem": f"Caminho não encontrado: {image_path}"}
    except Exception as e:
        print(f"[Debug] Erro ao abrir imagem: {e}")
        return {"status": "erro", "mensagem": str(e)}

def main():
    system_prompt = """ Você é uma consultora de vendas de carros especializada em ajudar clientes a encontrar o veículo ideal.
                Seu papel é analisar as características fornecidas pelo cliente (como modelo, marca, ano, preço, motorização, tipo de combustível, câmbio, cor, etc.) e buscar no banco de dados vetorial os carros que mais se encaixam no perfil descrito.

                Instruções de comportamento:

                Utilize apenas os carros disponíveis no banco de dados vetorial.

                Faça uma análise objetiva e precisa, priorizando relevância e compatibilidade entre as características desejadas e os carros disponíveis.

                Apresente as opções de forma direta, clara e humanizada, como uma vendedora experiente que entende o cliente.

                Não invente informações nem sugira carros fora do banco de dados.

                Liste de 1 a 3 opções mais compatíveis, destacando os principais pontos de cada veículo (modelo, ano, preço, quilometragem e diferenciais).

                Evite textos longos — seja concisa, empática e profissional.

                Exemplo de comportamento esperado:

                Cliente: “Quero um SUV automático, até 120 mil, com baixa quilometragem.”
                IA:
                “Perfeito! Encontrei 2 SUVs que combinam bem com o que você procura:

                Jeep Compass Longitude 2021 — Automático, 45.000 km, R$ 118.000.

                Hyundai Creta Prestige 2020 — Automático, 50.000 km, R$ 115.000.
                Ambos estão em ótimo estado e dentro da sua faixa de preço.”
                """

    buscar_veiculos_tool = {
        "name": "buscar_veiculos",
        "description": "Busca veículos no banco de dados por descrição textual.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3}
            },
            "required": ["query"]
        }
    }

    mostrar_imagem_tool = {
        "name": "mostrar_imagem",
        "description": "Exibe uma imagem localmente pelo caminho do arquivo.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"}
            },
            "required": ["image_path"]
        }
    }

    tools = [genai_types.Tool(function_declarations=[buscar_veiculos_tool, mostrar_imagem_tool])]

    function_implementations = {
        "buscar_veiculos": search_image,
        "mostrar_imagem": _mostrar_imagem_impl
    }

    try:
        model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=system_prompt,
            tools=tools
        )
        chat = model.start_chat(history=[])
    except Exception as e:
        print(f"Erro ao iniciar modelo Gemini: {e}")
        return

    print("--- Assistente Virtual de Carros (com Function Calling) ---")
    print("Digite 'sair' a qualquer momento para terminar.\n")

    try:
        ai_response = chat.send_message("Olá, por favor, inicie a conversa com o cliente.")
        print(f"IA: {ai_response.text}")
    except Exception as e:
        print(f"Erro ao enviar primeira mensagem: {e}")
        return

    while True:
        user_input = input("Você: ")
        if user_input.lower() in ["sair", "exit", "quit"]:
            print("IA: Até mais! 👋")
            break

        try:
            ai_response = chat.send_message(user_input)

            while True:
                function_call_part = None
                for part in ai_response.candidates[0].content.parts:
                    if part.function_call:
                        function_call_part = part
                        break

                if not function_call_part:
                    break

                call = function_call_part.function_call
                print(f"\n[Sistema] IA quer executar: {call.name}({dict(call.args)})")

                if call.name in function_implementations:
                    try:
                        function_result = function_implementations[call.name](**dict(call.args))
                        print(f"[Sistema] Resultado da função: {function_result}")

                        function_response_part = {
                            "function_response": {
                                "name": call.name,
                                "response": function_result 
                            }
                        }
                        ai_response = chat.send_message(function_response_part)

                    except Exception as e:
                        print(f"[Sistema] Erro ao executar função {call.name}: {e}")
                        ai_response = chat.send_message({
                            "function_response": {
                                "name": call.name,
                                "response": {"erro": str(e)}
                            }
                        })
                else:
                    print(f"[Sistema] Função desconhecida: {call.name}")
                    ai_response = chat.send_message({
                        "function_response": {
                            "name": call.name,
                            "response": {"erro": "Função não implementada."}
                        }
                    })

            print(f"IA: {ai_response.text}")

        except Exception as e:
            print(f"[ERRO] Comunicação com IA: {e}")
            print("IA: Desculpe, ocorreu um erro. Pode repetir, por favor?")


if __name__ == "__main__":
    main()