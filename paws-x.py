from sentence_transformers import SentenceTransformer, util
from datasets import load_dataset
import numpy as np
from tqdm import tqdm

# Import ALL metrics from your new similarity_metrics.py
from similarity_metrics import (
    sim_svd,
    sim_chamfer,
    sim_mmd,
    sim_wasserstein,
    sim_gromov_wasserstein,
    sim_spectral,
    sim_tda
)

model = SentenceTransformer("sentence-transformers/stsb-mpnet-base-v2")


def get_token_embeddings(text):
    return model.encode(text, output_value='token_embeddings',
                        convert_to_tensor=True).cpu().numpy()


lang = "ko"
# ===== Load Dataset =====
ds = load_dataset("paws-x", lang, split="test")

metrics = {
    "Cosine": [],
    "SVD": [],
    "Chamfer": [],
    "MMD": [],
    "Wasserstein": [],
    "GW": [],
    "Spectral": [],
    "TDA": []
}

gold = []

print(f"\nRunning PAWS-X {lang} evaluation...\n")

for item in tqdm(ds):
    s1, s2 = item['sentence1'], item['sentence2']
    gold.append(item['label'])

    # SBERT cosine baseline
    e1 = model.encode(s1, convert_to_tensor=True)
    e2 = model.encode(s2, convert_to_tensor=True)
    metrics["Cosine"].append(util.cos_sim(e1, e2).item())

    # Token-level embeddings
    X1 = get_token_embeddings(s1)
    X2 = get_token_embeddings(s2)

    metrics["SVD"].append(sim_svd(X1, X2, k=64))
    metrics["Chamfer"].append(sim_chamfer(X1, X2))
    metrics["MMD"].append(sim_mmd(X1, X2))
    metrics["Wasserstein"].append(sim_wasserstein(X1, X2))
    metrics["GW"].append(sim_gromov_wasserstein(X1, X2))
    metrics["Spectral"].append(sim_spectral(X1, X2))
    metrics["TDA"].append(sim_tda(X1, X2))


def accuracy(scores):
    preds = (np.array(scores) >= 0.5).astype(int)
    return np.mean(preds == np.array(gold))


print(f"\n================ RESULTS (PAWS-X {lang}) ================")
for name, vals in metrics.items():
    print(f"{name:12}: {accuracy(vals):.4f}")
print("====================================================\n")
