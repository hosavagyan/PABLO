import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def evaluate(file_path):
    if not os.path.exists(file_path):
        print(f"File {file_path} not found.")
        return

    # Load the results
    df = pd.read_csv(file_path)

    # Group by prefix_length and data_dependency and compute averages
    grouped = df.groupby(['prefix_length', 'data_dependency']).agg({
        'number_of_patterns': 'mean',
        'local_fidelity': 'mean',
        'global_fidelity': 'mean'
    }).reset_index()

    grouped.to_csv('evaluation/results.csv', index=False)

    print("Average results per prefix_length and data_dependency:")
    print(grouped.to_string(index=False))

    # Plot 1: local_fidelity on y axis, prefix_length on x axis for each data_dependency
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped, x='prefix_length', y='local_fidelity', hue='data_dependency', marker='o')
    plt.title('Prefix Length vs Local Fidelity')
    plt.ylabel('Average Local Fidelity')
    plt.xlabel('Prefix Length')
    plt.grid(True)
    plt.savefig('evaluation/prefix_length_vs_local_fidelity.png')
    print("Saved plot: prefix_length_vs_local_fidelity.png")

    # Plot 2: prefix_length on x axis, number_of_patterns on y axis for each data_dependency
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped, x='prefix_length', y='number_of_patterns', hue='data_dependency', marker='o')
    plt.title('Number of Patterns vs Prefix Length')
    plt.xlabel('Prefix Length')
    plt.ylabel('Average Number of Patterns')
    plt.grid(True)
    plt.savefig('evaluation/prefix_length_vs_number_of_patterns.png')
    print("Saved plot: prefix_length_vs_local_fidelity.png")

if __name__ == "__main__":
    file_path = 'results_mix/sepsis_cases_1_results_impressed.csv'
    evaluate(file_path)
