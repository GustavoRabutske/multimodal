import os
import google.generativeai as genai
from pinecone import Pinecone, ServerlessSpec 
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import numpy as np
from dotenv import load_dotenv

#EXECUTE ESSE SCRIPT APENAS PARA INSERIR OS ARQUIVOS INICIAIS NO BANCO DE DADOS PINECONE
#VOCÊ DEVE CRIAR UMA PASTA 'images/' NA RAIZ DO PROJETO E COLOCAR AS IMAGENS LÁ
#CADA IMAGEM DEVE TER O NOME EXATO CONFORME INDICADO NO DICIONÁRIO 'VEICULOS_PARA_CADASTRAR'

# --- Configuração ---
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY não encontrada no arquivo .env")

# --- Modelos CLIP ---
print("Carregando modelo CLIP...")
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
print("Modelo CLIP carregado.")

# --- Função de Embedding ---
def get_image_embedding(image_path: str):
    """Gera o embedding CLIP para uma imagem."""
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        outputs = model.get_image_features(**inputs)
        embedding = outputs.cpu().detach().numpy()[0]
        return embedding / np.linalg.norm(embedding) # Normaliza o vetor
    except Exception as e:
        print(f"Erro ao processar imagem {image_path}: {e}")
        return None

# --- Função de Embedding de Texto (para a galeria) ---
def get_text_embedding(text: str):
    """Gera o embedding CLIP para um texto."""
    inputs = processor(text=text, return_tensors="pt", padding=True)
    outputs = model.get_text_features(**inputs)
    embedding = outputs.cpu().detach().numpy()[0]
    return embedding / np.linalg.norm(embedding)

# --- Dados dos Veículos ---
# CRIE AS IMAGENS NA PASTA 'images/' COM OS NOMES INDICADOS
VEICULOS_PARA_CADASTRAR = [
    {
        "id": "bmw-m3-azul",
        "image_path": "images/m3-azul.jpg",
        "description": "BMW M3 (F80): O sedã esportivo icônico. Equipado com motor 3.0L Bi-Turbo de 6 cilindros em linha, 431 cv, câmbio M DKG de 7 marchas. Acelera de 0 a 100 km/h em 4.1 segundos. Interior de couro com detalhes em fibra de carbono. Teto solar elétrico. Ano 2017, 40.000 km, R$ 380.000."
    },
    {
        "id": "tesla-model-3-branco",
        "image_path": "images/tesla-model-3-branco.jpeg",
        "description": "Tesla Model 3 Long Range: Carro elétrico premium com autonomia de 580 km (WLTP), tração integral e aceleração de 0 a 100 km/h em 4.4 segundos. Piloto automático avançado (Autopilot). Interior minimalista com tela central de 15 polegadas. Carregamento super rápido. Ano 2022, 15.000 km, R$ 280.000."
    },
    {
        "id": "fiat-cronos-prata",
        "image_path": "images/fiat-cronos-prata.jpeg",
        "description": "Fiat Cronos Drive 1.3: Sedã compacto e econômico, ideal para a cidade. Motor 1.3 Firefly de 109 cv (etanol), câmbio manual de 5 marchas. Central multimídia com tela de 7 polegadas. Grande porta-malas (525 litros). Ano 2021, 30.000 km, R$ 75.000."
    },
    {
        "id": "honda-hrv-preto",
        "image_path": "images/honda-hrv-preto.jpeg",
        "description": "Honda HR-V EXL: SUV compacto com motor 1.5 turbo de 177 cv, câmbio CVT. Interior espaçoso e modular com Magic Seat. Teto solar panorâmico. Faróis Full LED. Ano 2023, 10.000 km, R$ 160.000."
    },
    {
        "id": "toyota-corolla-hibrido",
        "image_path": "images/toyota-corolla-hibrido.jpeg",
        "description": "Toyota Corolla Altis Premium Híbrido: Sedã médio com tecnologia híbrida flex. Motor 1.8 + elétrico, potência combinada de 122 cv, câmbio CVT. Consumo exemplar (até 17 km/l na cidade). Toyota Safety Sense. Interior em couro. Ano 2022, 25.000 km, R$ 155.000."
    },
    {
        "id": "jeep-compass-branco",
        "image_path": "images/jeep-compass-branco.jpeg",
        "description": "Jeep Compass Longitude: SUV diesel 4x4. Motor 2.0 turbodiesel de 170 cv, câmbio automático de 9 marchas. Tração 4x4, seletor de terrenos. Central multimídia de 8.4 polegadas. Ano 2021, 55.000 km, R$ 135.000."
    },
    {
        "id": "vw-nivus-vermelho",
        "image_path": "images/vw-nivus-vermelho.jpeg",
        "description": "VW Nivus Highline: SUV Coupé com motor 1.0 TSI de 128 cv, câmbio automático de 6 marchas. Design esportivo. Painel digital (Active Info Display) e central multimídia VW Play. Faróis e lanternas em LED. Ano 2023, 8.000 km, R$ 130.000."
    }
]


def embedding_and_insert(index):
    """Gera embeddings para os veículos e os insere no Pinecone."""
    if not os.path.exists("images"):
        os.makedirs("images")
        print("Criada pasta 'images/'. Por favor, adicione as imagens lá.")
        return

    vectors_to_upsert = []
    processed_ids = set() # Para evitar IDs duplicados

    print("Iniciando processo de embedding e inserção de veículos...")

    for veiculo in VEICULOS_PARA_CADASTRAR:
        car_id = veiculo["id"]
        image_path = veiculo["image_path"]
        description = veiculo["description"]

        if car_id in processed_ids:
            print(f"Aviso: ID '{car_id}' duplicado. Ignorando.")
            continue
        processed_ids.add(car_id)

        if not os.path.exists(image_path):
            print(f"ATENÇÃO: Imagem não encontrada para o ID '{car_id}' no caminho '{image_path}'. Pulando este veículo.")
            continue

        try:
            # Gerar embedding da imagem
            image_embedding = get_image_embedding(image_path)
            
            if image_embedding is None:
                print(f"Falha ao gerar embedding para '{car_id}'. Pulando.")
                continue

            vectors_to_upsert.append({
                "id": car_id,
                "values": image_embedding.tolist(),
                "metadata": {
                    "image_path": image_path,
                    "description": description
                }
            })
            print(f"Embedding gerado para '{car_id}' ({image_path}).")

        except Exception as e:
            print(f"Erro ao processar '{car_id}' ({image_path}): {e}")

    if vectors_to_upsert:
        print(f"Inserindo {len(vectors_to_upsert)} veículos no Pinecone...")
        # Upsert em batches para melhor performance se houver muitos itens
        for i in range(0, len(vectors_to_upsert), 100): # Upsert de 100 em 100 itens
            batch = vectors_to_upsert[i:i + 100]
            try:
                index.upsert(vectors=batch, namespace="images")
            except Exception as e:
                print(f"Erro durante o upsert no Pinecone: {e}")
                return
        print("Inserção no Pinecone concluída com sucesso.")
    else:
        print("Nenhum veículo válido para inserir. Verifique se as imagens existem na pasta 'images/'.")


# --- Main ---
if __name__ == "__main__":
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index_name = 'multimodal'
        
        # Verifica se o índice existe (forma correta para a nova API)
        if index_name not in [index_info['name'] for index_info in pc.list_indexes()]:
            print(f"Criando índice '{index_name}' (Serverless)...")
            pc.create_index(
                name=index_name,
                dimension=768, # Dimensão do embedding CLIP
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            print(f"Índice '{index_name}' criado com sucesso.")
        else:
            print(f"Índice '{index_name}' já existe.")
        
        index = pc.Index(index_name)
        print(f"Sucesso ao configurar banco de dados Pinecone: {index_name}")

        embedding_and_insert(index)

    except Exception as e:
        print(f"Erro no script de inserção: {e}")