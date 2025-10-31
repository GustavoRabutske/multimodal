from pinecone import Pinecone
from transformers import CLIPModel, CLIPProcessor
from dotenv import load_dotenv
import numpy as np
import os
from PIL import Image
import google.generativeai as genai

load_dotenv()

genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index('multimodal')

def ask_ai(prompt, context=""):
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    full_prompt = "Atue como um assistente de busca de imagens automotivas. Ao receber uma descrição textual de um carro, analise os detalhes fornecidos (como marca, modelo, cor, tipo de carroceria, etc.) e retorne as imagens mais relevantes do banco de dados de veículos."
    if context:
        full_prompt += f"Contexto: {context}. "
    full_prompt += f"Pergunta: {prompt}"
    
    response = model.generate_content(full_prompt)
    return response.text.strip()

def search_image(query, top_k=3):
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    inputs = processor(text=query, return_tensors="pt", padding=True)
    outputs = model.get_text_features(**inputs)

    embedding = outputs.cpu().detach().numpy()[0]
    embedding = embedding / np.linalg.norm(embedding)

    results = index.query(
        vector=embedding.tolist(),
        top_k=top_k,
        include_metadata=True,
        namespace="images"
    )

    if "matches" not in results:
        results["matches"] = []

    return results
