import os, json, tqdm
import torch
from typing import Dict, List, Union, Optional, Tuple
from sentence_transformers import SentenceTransformer

class RagDatabase:
    """
    A simple and practical RAG vector database:
    - text -> embedding -> storage
    - Top-K semantic retrieval
    - savable and loadable
    """

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        primary_key_embeddings: torch.Tensor,
        columns: Dict[str, List]
    ):
        self.embedding_model = embedding_model
        self.primary_key_embeddings = primary_key_embeddings  # [N, d]
        self.columns = columns  # {"content":[...], "title":[...]...}

    # ========= Core retrieval =========
    def retrieve_index_and_similarity(
        self, query: Union[str, torch.Tensor], top_k:int=4
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if isinstance(query, str):
            query = self.embedding_model.encode(query, convert_to_tensor=True)

        similarity = torch.linalg.vecdot(query, self.primary_key_embeddings)  # dot sim
        scores, idxs = torch.topk(similarity, top_k)
        return idxs, scores

    def retrieve_with_similarity(
        self, query: Union[str, torch.Tensor], top_k:int=4, return_index=False
    ):
        idxs, scores = self.retrieve_index_and_similarity(query, top_k)
        result = {k: [v[i] for i in idxs] for k, v in self.columns.items()}
        print(result)
        return (result, scores, idxs) if return_index else (result, scores)

    def retrieve(self, query, top_k=4):
        docs, _ = self.retrieve_with_similarity(query, top_k)
        return docs

    # ========= Build database =========
    @classmethod
    def from_texts(
        cls, 
        embedding_model: SentenceTransformer, 
        texts: List[str], 
        extra_columns: Optional[Dict[str, List]] = None, 
        batch_size: int = 16
    ):
        """
        Build the vector database.
        `texts` is used as the primary text and mapped to content.
        """
        n = len(texts)
        columns = {"content": texts}

        # Add extra columns, such as title or ID, if provided
        if extra_columns:
            for k,v in extra_columns.items():
                assert len(v) == n
                columns[k] = v

        # Compute embeddings
        embs = []
        for i in tqdm.tqdm(range(0, n, batch_size), desc="Embedding"):
            batch = texts[i:i+batch_size]
            embs.append(
                embedding_model.encode(batch, convert_to_tensor=True, normalize_embeddings=True)
            )
        embs = torch.cat(embs, dim=0)

        return cls(embedding_model, embs, columns)

    # ========= Save and load =========
    def save(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.primary_key_embeddings, os.path.join(save_dir, "primary_keys.pth"))
        with open(os.path.join(save_dir, "columns.json"), "w") as f:
            json.dump(self.columns, f, ensure_ascii=False)

    @classmethod
    def load(cls, load_dir, embedding_model):
        device = embedding_model.device
        pk = torch.load(os.path.join(load_dir, "primary_keys.pth")).to(device)
        columns = json.load(open(os.path.join(load_dir, "columns.json")))
        return cls(embedding_model, pk, columns)


class DPRagDatabase:
    """
    Differential privacy version aligned with the RagDatabase interface.
    """

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        primary_key_embeddings: torch.Tensor,
        columns: Dict[str, List]
    ):
        self.embedding_model = embedding_model
        self.primary_key_embeddings = primary_key_embeddings  # [N, d]
        self.columns = columns

    def dp_retrieve_index_and_similarity(
        self,
        query: Union[str, torch.Tensor],
        epsilon: float,
        p: float = 0.1,
        alpha: float = 1.0,
        min_tau_bins: int = 100
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        DP retrieval based on the Exponential Mechanism.
        """

        # 1. Encode query
        if isinstance(query, str):
            query = self.embedding_model.encode(
                query, convert_to_tensor=True, normalize_embeddings=True
            )

        # 2. Similarity
        similarity = torch.matmul(self.primary_key_embeddings, query)

        # 3. Sort
        sorted_scores, sorted_indices = torch.sort(similarity, descending=True)

        # 4. Weights
        s_max, s_min = sorted_scores.max(), sorted_scores.min()
        delta = (s_max - s_min).clamp(min=1e-6)
        weights = torch.exp(alpha * (sorted_scores - s_max) / delta)

        # 5. Tau discretization
        tau_candidates = torch.linspace(
            s_min.item(), s_max.item(), min_tau_bins,
            device=sorted_scores.device
        )

        # 6. Utility computation
        utilities = []
        total_weight = weights.sum()
        for tau in tau_candidates:
            mask = sorted_scores >= tau
            selected_weight = weights[mask].sum()
            utility = -torch.abs(selected_weight - p * total_weight)
            utilities.append(utility)
        utilities = torch.stack(utilities)

        # 7. Exponential mechanism
        probs = torch.exp(epsilon * utilities / 2)
        probs = probs / probs.sum()

        tau = tau_candidates[torch.multinomial(probs, 1)]
        mask = sorted_scores >= tau

        return sorted_indices[mask], sorted_scores[mask]

    def retrieve_with_similarity(
        self,
        query: Union[str, torch.Tensor],
        epsilon: float,
        p: float = 0.1,
        alpha: float = 1.0,
        min_tau_bins: int = 100,
        return_index: bool = False
    ):
        idxs, scores = self.dp_retrieve_index_and_similarity(
            query, epsilon, p, alpha, min_tau_bins
        )

        result = {k: [v[i] for i in idxs] for k, v in self.columns.items()}
        return (result, scores, idxs) if return_index else (result, scores)
    
    @classmethod
    def load(cls, load_dir: str, embedding_model):
        """
        Same behavior as RagDatabase.load,
        except that it returns a DPRagDatabase instance.
        """
        device = embedding_model.device

        primary_key_embeddings = torch.load(
            os.path.join(load_dir, "primary_keys.pth"),
            map_location=device
        )

        with open(os.path.join(load_dir, "columns.json"), "r", encoding="utf-8") as f:
            columns = json.load(f)

        return cls(
            embedding_model=embedding_model,
            primary_key_embeddings=primary_key_embeddings,
            columns=columns
        )