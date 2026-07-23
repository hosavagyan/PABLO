import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def evaluate(file_path, tag):
    """Aggregate one *_results_impressed.csv by (prefix_length, data_dependency).

    `tag` namespaces the outputs so multiple datasets don't overwrite each other:
    writes evaluation/<tag>_results.csv and evaluation/<tag>_prefix_length_vs_*.png.
    """
    if not os.path.exists(file_path):
        print(f"File {file_path} not found.")
        return

    os.makedirs('evaluation', exist_ok=True)

    # Load the results
    df = pd.read_csv(file_path)

    # Group by prefix_length and data_dependency and compute averages
    grouped = df.groupby(['prefix_length', 'data_dependency']).agg({
        'number_of_patterns': 'mean',
        'local_fidelity': 'mean',
        'global_fidelity': 'mean'
    }).reset_index()

    grouped.to_csv(f'evaluation/{tag}_results.csv', index=False)

    print(f"\n=== {tag}: average results per prefix_length and data_dependency ===")
    print(grouped.to_string(index=False))

    # Plot 1: local_fidelity on y axis, prefix_length on x axis for each data_dependency
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped, x='prefix_length', y='local_fidelity', hue='data_dependency', marker='o')
    plt.title(f'{tag}: Prefix Length vs Local Fidelity')
    plt.ylabel('Average Local Fidelity')
    plt.xlabel('Prefix Length')
    plt.grid(True)
    plt.savefig(f'evaluation/{tag}_prefix_length_vs_local_fidelity.png')
    plt.close()
    print(f"Saved plot: {tag}_prefix_length_vs_local_fidelity.png")

    # Plot 2: prefix_length on x axis, number_of_patterns on y axis for each data_dependency
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped, x='prefix_length', y='number_of_patterns', hue='data_dependency', marker='o')
    plt.title(f'{tag}: Number of Patterns vs Prefix Length')
    plt.xlabel('Prefix Length')
    plt.ylabel('Average Number of Patterns')
    plt.grid(True)
    plt.savefig(f'evaluation/{tag}_prefix_length_vs_number_of_patterns.png')
    plt.close()
    print(f"Saved plot: {tag}_prefix_length_vs_number_of_patterns.png")

if __name__ == "__main__":
    # v5_ca_only run (FCP + DCP only), outputs archived under runs_archive/v5_ca_only/
    run_dir = 'runs_archive/v5_ca_only/results_mix'
    datasets = [
        (f'{run_dir}/bpic2012_O_ACCEPTED-COMPLETE_results_impressed.csv', 'v5_bpic2012_O_ACCEPTED'),
        (f'{run_dir}/sepsis_cases_2_results_impressed.csv', 'v5_sepsis_cases_2'),
    ]
    for file_path, tag in datasets:
        evaluate(file_path, tag)
