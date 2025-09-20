# Iris Dataset Analysis Project

A comprehensive Python data analysis project exploring the famous Iris flower dataset using pandas, matplotlib, and seaborn for statistical analysis and visualization.

## 📋 Project Overview

This project performs a complete analysis of the Iris dataset, including:
- Dataset loading and exploration
- Basic statistical analysis
- Data visualization with multiple chart types
- Species comparison and insights

## 🌸 Dataset Information

The Iris dataset contains 150 samples of iris flowers with:
- **Features**: Sepal length, sepal width, petal length, petal width (in cm)
- **Species**: Setosa, Versicolor, Virginica
- **Size**: 150 samples (50 per species)

## 🚀 Features

### Task 1: Data Loading & Exploration
- Load the Iris dataset from scikit-learn
- Display basic dataset information
- Check for missing values and data quality

### Task 2: Statistical Analysis
- Generate descriptive statistics
- Group analysis by species
- Correlation analysis between features
- Key insights and findings

### Task 3: Data Visualization
- **Line Chart**: Average measurements by species
- **Bar Chart**: Comparative measurements
- **Histogram**: Distribution of sepal length
- **Scatter Plot**: Sepal length vs petal length relationship
- **Pairplot**: Pairwise relationships between all features
- **Box Plot**: Distribution analysis by species

## 📊 Generated Visualizations

The script generates three high-quality PNG files:
1. `iris_analysis_visualizations.png` - Multi-panel analysis dashboard
2. `iris_pairplot.png` - Comprehensive pairwise feature relationships
3. `iris_boxplot.png` - Species comparison box plots

## 🛠️ Requirements

- Python 3.7+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## 📦 Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/iris-dataset-analysis.git
cd iris-dataset-analysis
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## 🏃‍♂️ Usage

Run the complete analysis:
```bash
python app.py
```

The script will:
1. Load and explore the dataset
2. Perform statistical analysis
3. Generate and save visualizations
4. Display comprehensive results in the terminal

## 📈 Key Findings

- **No missing values** in the dataset - completely clean data
- **Virginica** species has the largest average measurements
- **Setosa** species has the smallest petals
- **Strong positive correlation** between petal length and petal width (0.96)
- **Versicolor** shows intermediate characteristics between the other two species

## 📁 Project Structure

```
iris-dataset-analysis/
├── app.py                              # Main analysis script
├── requirements.txt                    # Python dependencies
├── README.md                          # Project documentation
├── iris_analysis_visualizations.png  # Multi-panel dashboard
├── iris_pairplot.png                 # Pairwise relationships
└── iris_boxplot.png                  # Box plot analysis
```

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements or additional analysis features.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 📧 Contact

If you have any questions or suggestions, please feel free to reach out!

---

**Note**: This project was created as part of a data analysis assignment demonstrating Python data science capabilities with real-world datasets.