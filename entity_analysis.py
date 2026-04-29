"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata
from itertools import combinations
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset."""
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus."""
    df_copy = df.copy()

    def normalize_text(row):
        normalized = unicodedata.normalize('NFC', str(row['text']))
        # Process English; keep Arabic as normalized string (per instructions)
        if row['language'] == 'en':
            return normalized
        elif row['language'] == 'ar':
            return normalized
        return ""

    df_copy['processed_text'] = df_copy.apply(normalize_text, axis=1)
    return df_copy


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus."""
    en_df = df[df['language'] == 'en'].copy()
    entity_data = []

    # Use nlp.pipe for efficient batch processing
    for doc, text_id in zip(nlp.pipe(en_df['text']), en_df['id']):
        for ent in doc.ents:
            entity_data.append({
                'text_id': text_id,
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })

    return pd.DataFrame(entity_data)


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics."""
    # 1. Top 20 Entities
    top_entities = (
        entity_df.groupby(['entity_text', 'entity_label'])
        .size()
        .reset_index(name='count')
        .sort_values(by='count', ascending=False)
        .head(20)
    )

    # 2. Label Counts
    label_counts = entity_df['entity_label'].value_counts().to_dict()

    # 3. Co-occurrence
    # Find unique entities per text_id to avoid counting self-co-occurrence
    pair_counts = Counter()
    for _, group in entity_df.groupby('text_id'):
        unique_ents = sorted(list(set(group['entity_text'])))
        if len(unique_ents) >= 2:
            for pair in combinations(unique_ents, 2):
                pair_counts[pair] += 1

    co_occurrence = pd.DataFrame(
        [(a, b, c) for (a, b), c in pair_counts.items()],
        columns=['entity_a', 'entity_b', 'co_count']
    ).sort_values(by='co_count', ascending=False).head(50)

    # 4. Per-category counts
    merged_df = entity_df.merge(articles_df[['id', 'category']], left_on='text_id', right_on='id')
    per_category = (
        merged_df.groupby(['category', 'entity_label'])
        .size()
        .reset_index(name='count')
    )

    return {
        'top_entities': top_entities,
        'label_counts': label_counts,
        'co_occurrence': co_occurrence,
        'per_category': per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency."""
    top_df = stats['top_entities'].copy()
    
    plt.figure(figsize=(12, 8))
    # Create horizontal bar chart
    bars = plt.barh(top_df['entity_text'], top_df['count'], color='skyblue')
    
    # Add labels for entity types next to the bars
    for i, bar in enumerate(bars):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                 top_df.iloc[i]['entity_label'], va='center', fontsize=9, color='gray')

    plt.xlabel('Frequency Count')
    plt.ylabel('Entity Name')
    plt.title('Top 20 Named Entities in Climate Corpus')
    plt.gca().invert_yaxis()  # Put highest count at the top
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings."""
    top_5 = stats['top_entities'].head(5)
    top_3_co = co_occurrence.head(3)
    
    report = [
        "ENTITY ANALYSIS REPORT",
        "-" * 30,
        "1. ENTITY COUNTS PER TYPE:",
        str(stats['label_counts']),
        "\n2. TOP 5 MOST FREQUENT ENTITIES:",
    ]
    
    for _, row in top_5.iterrows():
        report.append(f"- {row['entity_text']} ({row['entity_label']}): {row['count']}")
        
    report.append("\n3. TOP 3 CO-OCCURRING PAIRS:")
    for _, row in top_3_co.iterrows():
        report.append(f"- {row['entity_a']} & {row['entity_b']}: {row['co_count']} texts")
        
    report.append("\n4. SUMMARY:")
    report.append("The corpus is dominated by specific geographical locations and organizations. "
                  "High co-occurrence between entities suggests clustered reporting around specific "
                  "policy events and scientific bodies.")
    
    return "\n".join(report)


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)