# 🏠 Intelligent Property Price Prediction (with GenAI)

**Project 9 — Capstone Project**

A modular machine learning system that predicts Melbourne property prices using classical ML models (Scikit-Learn), with a **LangGraph agent** that answers questions with the model's own numbers.

## 🌟 The AI agent

The chat is a **LangGraph agent**. A language model reads the question and decides which of three tools to call:

| Tool | What it does |
|------|--------------|
| `predict_property_price` | Runs the trained Random Forest model and says which values it had to assume |
| `get_market_statistics` | Number of sales, average and median price of a region, from the dataset |
| `search_knowledge_base` | RAG: searches the project report with a FAISS index |

Every answer shows its source. A price given without using a tool is rejected in code, not only by the prompt.

---

## 📁 Project Structure

```
GenAI/
├── app.py                  # Streamlit app: manual prediction and chat
├── ai_chat.py              # Connects the chat to the agent
├── agent.py                # LangGraph agent and its three tools
├── llm_provider.py         # Language models, tried in order
├── data_preprocessing.py   # Data loading, features, scikit-learn pipeline
├── train_model.py          # Training and evaluation
├── data/                   # Melbourne housing sales (13,580 rows)
├── models/                 # Trained pipeline and its scores
├── report/                 # Capstone report
└── tests/                  # Tests of the tools and the agent
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add a key for the chat

Create a free key at https://console.groq.com/keys and put it into a file named `.env`:

```bash
GROQ_API_KEY=your_key
```

On Streamlit Community Cloud, add the same line under **Settings → Secrets**, with the key in quotes. `OPENROUTER_API_KEY` works as a fallback. The manual prediction needs no key.

### 3. Train the Model (Optional)

If `models/best_model.pkl` doesn't exist, train the baseline model:

```bash
python train_model.py
```

### 4. Launch the Web App

Start the Streamlit application.

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`. You can flip between the **Manual Prediction Dashboard** and the **AI Real Estate Agent** tab!

---

## 🔬 Methodology

### Results

80% of the 13,580 sales were used for training and 2,716 for testing.

| Metric | Linear Regression | Random Forest |
|--------|-------------------|---------------|
| R² | 0.6005 | **0.7710** |
| MAE | $274,766 | **$187,162** |
| RMSE | $398,362 | **$301,623** |

### Agent

- **Language model**: gpt-oss-120b on Groq, then gpt-oss-20b when the first is busy
- **Report search**: TF-IDF vectors in a FAISS index, so that no paid embedding service is needed
- **Tests**: `python -m pytest`

### Scikit-Learn Pipeline
| Step | Numerical Features | Categorical Features |
|------|-------------------|---------------------|
| **Imputation** | `SimpleImputer(strategy='median')` | `SimpleImputer(strategy='most_frequent')` |
| **Transformation** | `StandardScaler` | `OneHotEncoder(handle_unknown='ignore')` |

---

## 🛠️ Tech Stack

- **LangGraph / LangChain** — agent and tools
- **FAISS** — vector search in the report
- **Scikit-Learn** — ML pipelines, models, preprocessing
- **Pandas / NumPy** — Data manipulation
- **Streamlit** — Interactive UI tabs and Chat
- **Joblib** — Model serialization

---

## 📄 License

This project is for educational purposes as part of a Gen AI Capstone project, complying strictly with Agentic AI and GenAI Evaluation Criteria.
