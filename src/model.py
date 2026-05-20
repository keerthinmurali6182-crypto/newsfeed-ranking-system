import torch
import torch.nn as nn

class NewsfeedRankingModel(nn.Module):
    def __init__(self, sparse_dims, dense_dim, embedding_dim=16):
        """
        Deep Neural Network designed for Content Customization Ranking with Time Decay.
        """
        super(NewsfeedRankingModel, self).__init__()
        
        # Build independent localized embedding layers matching your input shapes
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
            for vocab_size in sparse_dims
        ])
        
        # ADDED: Initialize a learnable decay lambda parameter for time-decay modeling
        # Starting it at 0.1 as a standard baseline initialization weight
        self.decay_lambda = nn.Parameter(torch.tensor([0.1], dtype=torch.float32))
        
        # Calculate combined dimensions fed into deep layers
        total_input_dim = (len(sparse_dims) * embedding_dim) + dense_dim + 1
        
        # Multi-Layer Perceptron Core Pipeline
        self.mlp = nn.Sequential(
            nn.Linear(total_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid() # Squashes outcomes into 0.0-1.0 probability charts
        )

    def forward(self, sparse_inputs, dense_inputs, age_inputs):
        # 1. Process sparse data indices safely through dedicated Embedding maps
        embedded = [
            self.embeddings[i](sparse_inputs[:, i]) 
            for i in range(len(self.embeddings))
        ]
        
        # Flatten and combine all categorical feature paths
        sparse_flat = torch.cat(embedded, dim=1)
        
        # 2. Concat all vectors into a singular multi-modal matrix
        combined_features = torch.cat([sparse_flat, dense_inputs, age_inputs], dim=1)
        
        # 3. Predict engagement base probabilities
        predictions = self.mlp(combined_features)
        
        # Note: If your training script passes an explicit 'time_delta' feature, 
        # you would apply the decay logic here: predictions * torch.exp(-self.decay_lambda * time_delta)
        
        return predictions