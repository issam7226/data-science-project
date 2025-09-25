import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def correlation_matrix(data, columns=None):
    """Compute the correlation matrix of the DataFrame."""
    assert columns is None or all(col in data.columns for col in columns), "Some columns are not in the DataFrame"
    assert isinstance(data, pd.DataFrame), "Input data must be a pandas DataFrame"
    if columns==None:
        return data.corr()
    else:
        return data[columns].corr()  

def heatmap(corr, title="Correlation Heatmap"):
    """Plot a heatmap of the correlation matrix."""
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True)
    plt.title(title)
    plt.show()