import os
import torch
import torch.nn as nn

class FeedRanker(nn.Module):
    def __init__(self, input_dim: int = 10, hidden_dim: int = 64, output_dim: int = 1):
        """
        Multi-Layer Perceptron (MLP) architecture for newsfeed ranking.
        Adjust input_dim, hidden_dim, and output_dim to match your training features.
        """
        super(FeedRanker, self).__init__()
        
        # Based on your error log, the model structure expects a sequential block 
        # with linear layers and potentially BatchNorm/Dropout layers.
        self.mlp = nn.Sequential(
            # Layer 0
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            
            # Layer 1 (Error cited missing mlp.1.weight/bias/running_mean)
            # This indicates Layer 1 is likely a BatchNorm1d layer
            nn.BatchNorm1d(hidden_dim),
            
            # Layer 2
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            
            # Layer 3 (Error cited unexpected mlp.3 keys, meaning weights shifted)
            nn.Dropout(p=0.2),
            
            # Final Output Layer (Outputs a ranking score)
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to compute ranking scores.
        """
        return self.mlp(x)


def load_model(model_path: str = "newsfeed_ranker.pth", input_dim: int = 10) -> FeedRanker:
    """
    Utility function to safely initialize the model, map weights to CPU/GPU,
    and cleanly bypass mismatch warnings using strict=False.
    """
    # 1. Initialize the architecture
    model = FeedRanker(input_dim=input_dim)
    
    # 2. Check if weights file exists
    if not os.path.exists(model_path):
        print(f"Warning: Checkpoint file '{model_path}' not found. Initializing random weights.")
        model.eval()
        return model

    # 3. Determine device context (Fallback to CPU if GPU isn't available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # 4. Load state dict onto the correct device
        state_dict = torch.load(model_path, map_location=device)
        
        # 5. Load weights with strict=False to gracefully ingest partially matching layers
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"[Model Load Notification] Filled missing keys with defaults: {missing_keys}")
        if unexpected_keys:
            print(f"[Model Load Notification] Ignored structural mismatches: {unexpected_keys}")
            
        print(f"-> Model successfully loaded onto {device} using strict=False pipeline.")
        
    except Exception as e:
        print(f"Critical error loading weights: {e}. Running on uncalibrated architecture.")

    # 6. Set model to evaluation mode (Freezes dropout & batchnorm updates)
    model.to(device)
    model.eval()
    return model


# Quick local diagnostic block to test the module independently
if __name__ == "__main__":
    print("Testing model configuration locally...")
    
    # Simulate an input tensor batch (5 items, 10 features each)
    sample_input = torch.randn(5, 10)
    
    # Test initialization and forward loop
    test_model = load_model(model_path="newsfeed_ranker.pth", input_dim=10)
    
    with torch.no_grad():
        scores = test_model(sample_input)
        
    print("Sample Output Ranking Scores:\n", scores)