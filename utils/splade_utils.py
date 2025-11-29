from sentence_transformers import SparseEncoder
import torch

class SpladeEmbedder:
    def __init__(self, model_name="naver/splade-v3"):
        """
        Initialize the SPLADE embedder.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SparseEncoder(model_name, device=self.device)

    def get_sparse_embedding(self, text: str) -> dict:
        """
        Generate a sparse embedding for a single text string.
        Returns a dictionary of {token_id: weight}.
        """
        embedding = self.model.encode_document([text])
        return self._to_dict(embedding)

    def _to_dict(self, vector) -> dict:
        """
        Convert a sparse vector (tensor or numpy) to a dictionary {index: weight}.
        """
        # If it's a dictionary (some versions might return this), handle it
        if isinstance(vector, dict):
             # Implementation depends on structure, but usually it's a tensor
             pass

        # Handle torch tensor
        if hasattr(vector, "is_sparse") and vector.is_sparse:
            vector = vector.to_dense()
        
        # Ensure 1D
        if len(vector.shape) > 1:
            vector = vector.flatten()

        if hasattr(vector, "nonzero"): 
            indices = vector.nonzero().squeeze().tolist()
            if isinstance(indices, int): indices = [indices]
            
            # Debugging
            # print(f"DEBUG: indices={indices}, vector_shape={vector.shape}")
            
            values = vector[indices].tolist()
            if isinstance(values, float): values = [values]
            return {int(k): float(v) for k, v in zip(indices, values)}
        
        # Handle numpy array
        if hasattr(vector, "shape"):
             import numpy as np
             indices = np.nonzero(vector)[0].tolist()
             values = vector[indices].tolist()
             return {int(k): float(v) for k, v in zip(indices, values)}

        return {}

if __name__ == "__main__":
    embedder = SpladeEmbedder()
    text = "Hello world"
    vector = embedder.get_sparse_embedding(text)
    print(f"Vector for '{text}': {vector}")
