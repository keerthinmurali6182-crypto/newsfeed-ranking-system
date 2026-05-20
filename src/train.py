import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_feed_loaders
from model import NewsfeedRankingModel
from sklearn.metrics import roc_auc_score

def execute_pipeline():
    # Parameters
    EPOCHS = 10
    BATCH_SIZE = 32
    LR = 0.002
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing ranker pipeline on device: {device}")
    
    # Load dataset channels
    train_loader, val_loader, sparse_dims, dense_dim = get_feed_loaders(batch_size=BATCH_SIZE)
    
    model = NewsfeedRankingModel(sparse_dims, dense_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.BCELoss()
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for sparse, dense, age, targets in train_loader:
            sparse, dense, age, targets = sparse.to(device), dense.to(device), age.to(device), targets.to(device)
            
            # Forward computation
            predictions = model(sparse, dense, age)
            loss = criterion(predictions, targets)
            
            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        # Validation evaluation step
        model.eval()
        val_targets, val_preds = [], []
        with torch.no_grad():
            for sparse, dense, age, targets in val_loader:
                sparse, dense, age = sparse.to(device), dense.to(device), age.to(device)
                preds = model(sparse, dense, age)
                
                val_targets.extend(targets.numpy())
                val_preds.extend(preds.cpu().numpy())
                
        auc = roc_auc_score(val_targets, val_preds)
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {epoch_loss/len(train_loader):.4f} | Val ROC-AUC: {auc:.4f} | Learned Decay Lambda: {model.decay_lambda.item():.4f}")

    # Save state dict
    torch.save(model.state_dict(), 'newsfeed_ranker.pth')
    print("Newsfeed ranking pipeline complete. Artifact written to 'newsfeed_ranker.pth'.")

if __name__ == "__main__":
    execute_pipeline()