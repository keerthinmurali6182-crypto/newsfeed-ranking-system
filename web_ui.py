import streamlit as st
import requests

# Set page configurations
st.set_page_config(page_title="Newsfeed Ranker UI", layout="centered")

st.title("📱 Newsfeed Ranking System Simulator")
st.write("Simulate features for different posts and see how the PyTorch model ranks them.")

# Configuration for backend connectivity
API_URL = "http://127.0.0.1:8000/predict"

st.sidebar.header("API Configuration")
backend_url = st.sidebar.text_input("FastAPI Endpoint URL", value=API_URL)

st.subheader("1. Setup Post Features")
st.write("Adjust simulated engagement metrics (e.g., recency, likes, shares, user affinity weights).")

# Setup manual inputs for 3 simulated posts
posts_data = []
num_features = 10

for i in range(1, 4):
    with st.expander(f"Post #{i} Configuration", expanded=True):
        col1, col2 = st.columns([1, 4])
        with col1:
            post_id = st.number_input(f"Post ID", min_value=100, max_value=999, value=100*i + i, key=f"id_{i}")
        with col2:
            st.write("Adjust Feature Matrix Slider Valuations:")
            # Generate a sequence of values to act as our feature vector
            f_val = st.slider(f"Base Feature Multiplier for Post {post_id}", 0.1, 2.0, 0.5 * i, key=f"slide_{i}")
            # Construct mock features array matching the size expected by model (10 elements)
            features = [f_val * (j + 1) * 0.15 for j in range(num_features)]
            st.caption(f"Feature Vector: `{[round(f, 2) for f in features]}`")
            
        posts_data.append({"post_id": post_id, "features": features})

st.markdown("---")
st.subheader("2. Run Model Inference")

if st.button("🚀 Calculate Rankings", type="primary"):
    payload = {"posts": posts_data}
    
    try:
        with st.spinner("Communicating with FastAPI Model Server..."):
            response = requests.post(backend_url, json=payload)
            
        if response.status_code == 200:
            results = response.json().get("ranked_posts", [])
            
            st.success("Rankings computed successfully!")
            st.subheader("🏆 Sorted Newsfeed Output")
            
            # Render a clean ordered list representation of ranked outputs
            for rank, item in enumerate(results, start=1):
                st.info(f"**Rank {rank}:** Post ID `{item['post_id']}` — Score: **{item['score']}**")
        else:
            st.error(f"Backend Server returned an error code: {response.status_code}")
            st.json(response.json())
            
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to the backend server at `{backend_url}`. Make sure your FastAPI app is running in another terminal tab via uvicorn!")