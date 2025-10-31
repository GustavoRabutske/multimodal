from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
import os
from PIL import Image
import requests
from transformers import CLIPProcessor, CLIPModel
import numpy as np

load_dotenv()

def connect_db():
    api_key = os.getenv("PINECONE_API_KEY")
    try:
        pc = Pinecone(api_key=api_key)
        index_name = "multimodal"

        if index_name not in pc.list_indexes().names():
            pc.create_index_for_model(
                name=index_name,
                cloud="aws",
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
        print("Sucesso ao configurar banco de dados Pinecone")
        return pc.Index(index_name)
    except Exception as e:
        print(f"Erro ao configurar Pinecone: {e}")
        return None
    
def embedding_and_insert():
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    image_path = "images\\m3-azul.jpg"
    image = Image.open(image_path)
    
    inputs = processor(
        text=None,
        images=image,
        return_tensors="pt",
        padding=True
    )

    outputs = model.get_image_features(pixel_values=inputs['pixel_values'])

    embedding = outputs.cpu().detach().numpy()[0]
    embedding = embedding / np.linalg.norm(embedding)

    vectors = [
        {
            "id": "bmw-azul-bebe",
            "values": embedding.tolist(),
            "metadata": {
                "image_path": image_path,
                "description": "BMW M3 (F80): O sedã esportivo icônico. Equipado com motor 3.0L Bi-Turbo de 6 cilindros em linha e 431 cv, entrega performance de pista com tração traseira. Esta unidade na cor 'Yas Marina Blue' possui teto em fibra de carbono, câmbio M-DCT (ou manual) e uma dirigibilidade lendária.",
                "tags": ["BMW", "M3", "F80", "Série 3", "Sedã", "Esportivo", "Premium", "Alemão", "Azul", "Yas Marina Blue", "Teto de Carbono", "Fibra de Carbono", "Turbo", "Bi-Turbo", "6 cilindros", "Em linha", "3.0L", "431cv", "Performance", "Tração Traseira", "RWD", "Câmbio DCT", "M-DCT", "Automático"]
            }
        }
    ]

    index.upsert(vectors=vectors, namespace="images")
    print("Imagem inserida com sucesso no Pinecone!")

if __name__ == "__main__":
    index = connect_db()
    embedding_and_insert(index)