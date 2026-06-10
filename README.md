# Short Answer Scoring System

An NLP-based system that automatically scores student short answers by measuring their semantic similarity to a reference answer. It uses [Sentence-BERT](https://www.sbert.net/) (`all-MiniLM-L6-v2`) to embed answers and cosine similarity to produce a grade on a 0–10 scale.

## Features

- **Interactive web app** (`App.py`) built with Streamlit for scoring a single student answer against a reference answer in real time.
- **Batch evaluation** (`evaluate.py`) that scores a dataset of answer pairs and reports model performance against human scores.
- **Semantic understanding** powered by transformer-based sentence embeddings, so paraphrased answers are scored fairly rather than relying on exact keyword matching.

## How It Works

1. Both the reference answer and the student answer are encoded into dense vector embeddings using SBERT.
2. The cosine similarity between the two embeddings is computed (a value between 0 and 1).
3. The similarity is scaled to a 0–10 grade.

## Project Structure

```
NLP_Scoring/
├── App.py             # Streamlit web interface for scoring a single answer
├── evaluate.py        # Batch evaluation against a labeled dataset
├── answers.csv        # Sample dataset of reference/student answers with human scores
├── Requirements.txt   # Python dependencies
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Akhila-Bodepudi/short-answer-scorer.git
cd short-answer-scorer
```

2. (Recommended) Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

3. Install the dependencies:

```bash
pip install -r Requirements.txt
```

## Usage

### Run the web app

```bash
streamlit run App.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`), enter a reference answer and a student answer, then click **Score Answer** to view the cosine similarity and predicted score.

### Run batch evaluation

```bash
python evaluate.py
```

This reads `answers.csv`, scores each pair, and prints evaluation metrics comparing predicted scores to human scores.

## Dataset Format

`answers.csv` contains the following columns:

| Column             | Description                                  |
| ------------------ | -------------------------------------------- |
| `question`         | Identifier or text of the question           |
| `reference_answer` | The correct/model answer                     |
| `student_answer`   | The answer to be scored                      |
| `human_score`      | Ground-truth score (0–10) for evaluation     |

## Evaluation Metrics

`evaluate.py` reports the following metrics comparing predicted scores to human scores:

- **Mean Squared Error (MSE)**
- **Mean Absolute Error (MAE)**
- **Pearson Correlation**
- **Spearman Correlation**

## Tech Stack

- Python
- [Streamlit](https://streamlit.io/)
- [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- PyTorch
- scikit-learn, SciPy, pandas

## Citation

The embedding and similarity implementation is inspired by the [UKPLab/sentence-transformers](https://github.com/UKPLab/sentence-transformers) library.

## License

This project is intended for academic and educational purposes.
