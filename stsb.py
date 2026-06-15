from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
from scipy.stats import spearmanr
import numpy as np
from tqdm import tqdm

from similarity_metrics import (
    sim_svd,
    sim_chamfer,
    sim_mmd,
    sim_wasserstein,
    sim_gromov_wasserstein,
    sim_spectral,
    sim_tda,
    HAS_OT,
    HAS_RIPSER
)

print("[INFO] OT Enabled :", HAS_OT)
print("[INFO] TDA Enabled:", HAS_RIPSER)

model = SentenceTransformer("sentence-transformers/stsb-mpnet-base-v2")

# ===== Load STS-B validation split =====
ds = load_dataset("glue", "stsb", split="validation")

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


def get_token_embeddings(text):
    return model.encode(text, output_value='token_embeddings',
                        convert_to_tensor=True).cpu().numpy()


def clean_scores(scores, name):
    scores = np.array(scores)
    nan_mask = np.isnan(scores)
    if np.any(nan_mask):
        print(f"[WARN] {name}: {np.sum(nan_mask)} NaN -> 0.5")
        scores[nan_mask] = 0.5
    return scores


print("\nRunning STS-B Evaluation...\n")

for x in tqdm(ds):
    s1, s2 = x["sentence1"], x["sentence2"]
    gold.append(x["label"])  # 0-5 标签，无需归一化

    # Cosine baseline
    e1 = model.encode(s1, convert_to_tensor=True)
    e2 = model.encode(s2, convert_to_tensor=True)
    metrics["Cosine"].append(util.cos_sim(e1, e2).item())

    # Token embeddings
    X1 = get_token_embeddings(s1)
    X2 = get_token_embeddings(s2)

    metrics["SVD"].append(sim_svd(X1, X2, k=64))
    metrics["Chamfer"].append(sim_chamfer(X1, X2))
    metrics["MMD"].append(sim_mmd(X1, X2))
    metrics["Wasserstein"].append(sim_wasserstein(X1, X2))
    metrics["GW"].append(sim_gromov_wasserstein(X1, X2))
    metrics["Spectral"].append(sim_spectral(X1, X2))
    metrics["TDA"].append(sim_tda(X1, X2))


def spr(x): return spearmanr(x, gold).correlation


print("\n================ STS-B Spearman Correlation ================")
for name, values in metrics.items():
    values = clean_scores(values, name)
    print(f"{name:12}: {spr(values):.4f}")
print("============================================================\n")
