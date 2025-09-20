import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 60)
    print("TASK 1: LOAD AND EXPLORE THE DATASET")
    print("=" * 60)

    try:
        # Load the Iris dataset
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

        print("Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        print("\nFirst 5 rows of the dataset:")
        print(df.head())

        print("\nData types and missing values:")
        print(df.info())

        print("\nMissing values count:")
        print(df.isnull().sum())

        # Check for missing values
        if df.isnull().sum().sum() == 0:
            print("\nNo missing values found in the dataset!")
        else:
            print(f"\nFound {df.isnull().sum().sum()} missing values. Cleaning dataset...")
            # Fill missing values with mean for numerical columns
            numerical_columns = df.select_dtypes(include=[np.number]).columns
            df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].mean())
            print("Missing values filled with column means.")

        return df

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 60)

    if df is None:
        print("No dataset available for analysis.")
        return

    # Basic statistics
    print("Basic statistics of numerical columns:")
    print(df.describe())

    # Group analysis
    print("\nGroup analysis - Average measurements by species:")
    grouped = df.groupby('species').agg({
        'sepal length (cm)': 'mean',
        'sepal width (cm)': 'mean',
        'petal length (cm)': 'mean',
        'petal width (cm)': 'mean'
    }).round(2)
    print(grouped)

    # Additional insights
    print("\nInteresting findings:")
    print(f"- Setosa has the smallest petals (avg: {grouped.loc['setosa', 'petal length (cm)']} cm)")
    print(f"- Virginica has the largest sepals (avg: {grouped.loc['virginica', 'sepal length (cm)']} cm)")
    print(f"- Versicolor has the most balanced measurements")

    # Correlation analysis
    print("\nCorrelation between measurements:")
    correlation = df.drop('species', axis=1).corr()
    print(correlation.round(3))

def create_visualizations(df):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 60)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 60)

    if df is None:
        print("No dataset available for visualization.")
        return

    # Create a figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis - Multiple Visualizations', fontsize=16, fontweight='bold')

    # 1. Line chart (simulated time series of measurements)
    print("Creating line chart...")
    time_data = df.groupby('species').mean().reset_index()
    for column in ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']:
        axes[0, 0].plot(time_data['species'], time_data[column], marker='o', label=column)

    axes[0, 0].set_title('Average Measurements by Species (Line Chart)', fontweight='bold')
    axes[0, 0].set_xlabel('Species')
    axes[0, 0].set_ylabel('Measurement (cm)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Bar chart
    print("Creating bar chart...")
    species_means = df.groupby('species').mean()
    species_means.plot(kind='bar', ax=axes[0, 1])
    axes[0, 1].set_title('Average Measurements by Species (Bar Chart)', fontweight='bold')
    axes[0, 1].set_xlabel('Species')
    axes[0, 1].set_ylabel('Measurement (cm)')
    axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Histogram
    print("Creating histogram...")
    axes[1, 0].hist(df['sepal length (cm)'], bins=20, alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Distribution of Sepal Length (Histogram)', fontweight='bold')
    axes[1, 0].set_xlabel('Sepal Length (cm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Scatter plot
    print("Creating scatter plot...")
    scatter = axes[1, 1].scatter(df['sepal length (cm)'], df['petal length (cm)'],
                               c=df['species'].astype('category').cat.codes,
                               cmap='viridis', alpha=0.6, s=50)
    axes[1, 1].set_title('Sepal Length vs Petal Length (Scatter Plot)', fontweight='bold')
    axes[1, 1].set_xlabel('Sepal Length (cm)')
    axes[1, 1].set_ylabel('Petal Length (cm)')
    axes[1, 1].grid(True, alpha=0.3)

    # Add colorbar for scatter plot
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                                 markerfacecolor=scatter.cmap(scatter.norm(i)),
                                 label=species, markersize=8)
                     for i, species in enumerate(df['species'].unique())]
    axes[1, 1].legend(handles=legend_elements, title='Species')

    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("Visualizations saved as 'iris_analysis_visualizations.png'")
    plt.show()

    # Additional visualizations using seaborn
    print("\nCreating additional seaborn visualizations...")

    # Pairplot
    plt.figure(figsize=(12, 10))
    pairplot = sns.pairplot(df, hue='species', diag_kind='hist',
                           plot_kws={'alpha': 0.6, 's': 50})
    pairplot.fig.suptitle('Pairwise Relationships Between Measurements', y=1.02, fontweight='bold')
    plt.savefig('iris_pairplot.png', dpi=300, bbox_inches='tight')
    print("Pairplot saved as 'iris_pairplot.png'")

    # Box plots
    plt.figure(figsize=(12, 8))
    df_melted = df.melt(id_vars=['species'],
                       value_vars=['sepal length (cm)', 'sepal width (cm)',
                                 'petal length (cm)', 'petal width (cm)'])
    boxplot = sns.boxplot(x='variable', y='value', hue='species', data=df_melted)
    boxplot.set_title('Distribution of Measurements by Species (Box Plot)', fontweight='bold')
    boxplot.set_xlabel('Measurement Type')
    boxplot.set_ylabel('Value (cm)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('iris_boxplot.png', dpi=300, bbox_inches='tight')
    print("Box plot saved as 'iris_boxplot.png'")

def main():
    """
    Main function to execute all tasks
    """
    print("Starting Comprehensive Data Analysis...")

    # Task 1: Load and Explore
    df = load_and_explore_dataset()

    # Task 2: Basic Analysis
    basic_data_analysis(df)

    # Task 3: Visualization
    create_visualizations(df)

    print("\n" + "=" * 60)
    print("DATA ANALYSIS COMPLETE!")
    print("=" * 60)
    print("Summary of Analysis:")
    print("- Loaded Iris dataset with 150 samples and 5 features")
    print("- No missing values found - dataset was clean")
    print("- Virginica species has the largest average measurements")
    print("- Setosa species has the smallest petals")
    print("- Strong correlation between petal length and petal width")
    print("- Visualizations saved as PNG files for reference")

if __name__ == "__main__":
    main()
