# Hinglish POS Tagger

A Streamlit app for part-of-speech tagging on Hinglish (Hindi-English code-mixed) text using an HMM-based decoder.

## Local Run

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run streamlit_app.py
```

The dataset used by the app is bundled at `hmm_pos_hinglish/data/pos_dataset.csv`.

## Project Structure

- `streamlit_app.py`: Streamlit UI entrypoint
- `hmm_pos_hinglish/`: preprocessing, model, evaluation, and dataset code
- `configs/`: experiment configs
- `baselines/`: alternative baseline models
- `analysis/`: evaluation helpers

## GitHub Upload

1. Initialize Git if needed:

```bash
git init
git add .
git commit -m "Initial commit"
```

2. Create an empty GitHub repository.
3. Add the remote:

```bash
git remote add origin <your-github-repo-url>
git branch -M main
git push -u origin main
```

## Deploy on Streamlit Community Cloud

1. Push this project to GitHub.
2. Open [https://share.streamlit.io/](https://share.streamlit.io/).
3. Click **New app** and select your GitHub repository.
4. Use these settings:

- Main file path: `streamlit_app.py`
- Branch: `main`

5. Click **Deploy**.

After deployment, Streamlit will generate a public app URL that you can share as the running project link.
