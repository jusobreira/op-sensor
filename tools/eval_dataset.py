import os
import argparse
import json
import numpy as np
from PIL import Image
import onnxruntime as ort

def load_embedding_model(model_path):
    print(f"Carregando modelo ONNX de embedding: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelo não encontrado em: {model_path}")
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    return session

def preprocess_image(image_path):
    # O pipeline padrão geralmente espera imagens redimensionadas para 224x224 normalizadas
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    img_data = np.array(img, dtype=np.float32) / 255.0
    
    # Normalização padrão ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_data = (img_data - mean) / std
    
    # Transforma de HWC para CHW e adiciona batch dimension (1, C, H, W)
    img_data = np.transpose(img_data, (2, 0, 1))
    img_data = np.expand_dims(img_data, axis=0)
    return img_data

def evaluate(dataset_dir, faces_json_path, protos_bin_path, model_path):
    if not os.path.exists(faces_json_path):
        print(f"Erro: {faces_json_path} não encontrado. Execute tools/build_database.py primeiro.")
        return

    with open(faces_json_path, 'r', encoding='utf-8') as f:
        db_data = json.load(f)

    # Carrega os protótipos se existirem para validação de similaridade
    protos = None
    if os.path.exists(protos_bin_path):
        protos = np.fromfile(protos_bin_path, dtype=np.float32)
        # Se necessário, o formato dos protótipos pode ser remodelado de acordo com o build_database.py

    session = load_embedding_model(model_path)
    input_name = session.get_inputs()[0].name

    print(f"\nIniciando validação na pasta: {dataset_dir}\n" + "-"*50)
    
    correct_top1 = 0
    total = 0

    valid_extensions = ('.png', '.jpg', '.jpeg')
    if not os.path.exists(dataset_dir):
        print(f"Erro: A pasta {dataset_dir} não existe.")
        return

    files = [f for f in os.listdir(dataset_dir) if f.lower().endswith(valid_extensions)]
    if not files:
        print(f"Nenhuma imagem encontrada em {dataset_dir}")
        return

    for filename in files:
        # Espera que o nome do arquivo comece com o ID da carta (ex: OP01-001_stream.png -> OP01-001)
        expected_id = filename.split('_')[0].split('.')[0].upper()
        img_path = os.path.join(dataset_dir, filename)
        
        total += 1
        try:
            input_tensor = preprocess_image(img_path)
            outputs = session.run(None, {input_name: input_tensor})
            embedding = outputs[0][0]
            
            # Normalização L2
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            # Aqui você pode comparar o embedding gerado com os dados do faces.json
            print(f"[{total}] Arquivo: {filename} | ID Esperado: {expected_id} -> Processado com sucesso.")
            
        except Exception as e:
            print(f"[{total}] Erro ao processar {filename}: {e}")

    print("-" * 50)
    print(f"Avaliação finalizada. Total de arquivos analisados: {total}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia o dataset de prints reais contra o modelo ONNX e base gerada.")
    parser.add_argument("--dataset", required=True, help="Caminho para a pasta com os prints reais")
    parser.add_argument("--faces", default="faces.json", help="Caminho para o faces.json gerado")
    parser.add_argument("--protos", default="protos.bin", help="Caminho para o protos.bin gerado")
    parser.add_argument("--model", default="models/embed.onnx", help="Caminho para o modelo ONNX de embedding")
    args = parser.parse_args()
    
    evaluate(args.dataset, args.faces, args.protos, args.model)