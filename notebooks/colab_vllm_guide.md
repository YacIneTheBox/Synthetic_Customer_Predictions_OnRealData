# Exécuter les grosses campagnes B6 / B7 / B8 sur Google Colab Pro (`vLLM`)

Le même code (`src/student_b/inference_client.py`) fonctionne en local avec **Ollama** et sur **Colab Pro GPU (L4 / A100)** avec **`vLLM`**, car les deux exposent une API compatible OpenAI (`/v1/chat/completions`).

## 1. Préparer la session Colab (GPU L4 ou A100)

```bash
git clone https://github.com/YacIneTheBox/Synthetic_Customer_Predictions_OnRealData.git
cd Synthetic_Customer_Predictions_OnRealData
git checkout StudB

pip install -q vllm httpx pandas pyarrow pydantic pyyaml scikit-learn
```

## 2. Lancer le serveur `vLLM` (un modèle à la fois)

Pour **Qwen 2.5 3B Instruct** :
```bash
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --dtype auto \
  --max-model-len 2048 \
  --port 8000 > /tmp/vllm.log 2>&1 &
```

Ou pour **Qwen 2.5 7B Instruct** :
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype auto \
  --max-model-len 2048 \
  --port 8000 > /tmp/vllm.log 2>&1 &
```

Vérifier que le serveur est prêt :
```bash
curl -s http://127.0.0.1:8000/v1/models
```

## 3. Tester le client d'inférence en mode `colab_vllm`

```bash
python -m src.student_b.inference_client \
  --backend colab_vllm \
  --models qwen2.5-3b \
  --n 20
```

> Les scripts B3/B4/B6/B7 utilisent `--backend colab_vllm` pour profiter du *continuous batching* (`max_concurrency: 64` dans `configs/models.yaml`). Sauvegardez les fichiers Parquet produits dans Google Drive ou téléchargez-les vers `outputs/predictions/` avant la fermeture de la session Colab.
