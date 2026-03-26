import pandas as pd

def load_dataset(csv_path):
    """
    Load the POS-tagged code-mixed dataset
    """
    df = pd.read_csv(csv_path)

    # Ensure correct ordering
    df = df.sort_values(by=["sentence_id"])

    return df


def build_sentences(df):
    """
    Convert token-level dataframe into sentence-wise sequences
    Each sentence is a list of (token, pos_tag, language)
    """
    sentences = []
    current_sentence = []
    prev_sentence_id = None

    for _, row in df.iterrows():
        sentence_id = row["sentence_id"]
        token = str(row["token"])
        pos = row["pos_tag"]
        lang = row["language"]

        if prev_sentence_id is None or sentence_id == prev_sentence_id:
            current_sentence.append((token, pos, lang))
        else:
            sentences.append(current_sentence)
            current_sentence = [(token, pos, lang)]

        prev_sentence_id = sentence_id

    # append last sentence
    if current_sentence:
        sentences.append(current_sentence)

    return sentences


if __name__ == "__main__":
    csv_path = "data/pos_dataset.csv"

    df = load_dataset(csv_path)
    sentences = build_sentences(df)

    print(f"Total sentences loaded: {len(sentences)}")
    print("\nSample sentence:\n", sentences[0])
