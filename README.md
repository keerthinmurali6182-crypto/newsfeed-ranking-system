# Deep Neural Newsfeed Ranking System with Time Decay

This system builds an end-to-end multi-modal ranking engine for social network newsfeeds using PyTorch. The model simultaneously interprets historical engagement metrics and social signals while dynamically adjusting relevancy scores based on an integrated time-decay function.

## ⚡ Architectural Features
* **Multi-Modal Signals:** Synthesizes high-cardinality metadata (User/Author relations) with numerical interactions (Likes, Comments, Shares).
* **Trainable Time Decay Parameter:** Rather than relying on rigid heuristical constraints ($Affinity \times Weight \times Decay$), the system includes a parameterized mathematical exponent layer ($\gamma^{-\lambda t}$) that explicitly optimizes freshness weights continuously during backpropagation.
* **Regularization Overlays:** Employs Batch Normalization alongside custom Dropout modules to prevent item saturation.

## 🛠️ Getting Started
```bash
# Install system packages
pip install -r requirements.txt

# Trigger training cycle and validation loop
python src/train.py