import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import confusion_matrix

sns.set_theme(style="whitegrid")

class Visualizer:

    def __init__(self, output_dir="outputs/malware"):

        self.output_dir = output_dir

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

        print("Visualizer initialized successfully!")


    # 1. Plot Class Distribution
    def plot_class_distribution(
        self, data, target_column, title="Class Distribution"
    ):

        if target_column not in data.columns:
            raise ValueError(
                f"Target column '{target_column}' not found!"
            )

        plt.figure(figsize=(8, 5))

        sns.countplot(
            data=data,
            x=target_column,
            order=data[target_column].value_counts().index
        )

        plt.title(title)
        plt.xlabel("Class")
        plt.ylabel("Number of Samples")
        plt.tight_layout()

        file_path = os.path.join(
            self.output_dir,
            "class_distribution.png"
        )

        plt.savefig(file_path, dpi=300)
        plt.show()
        plt.close()

        print(f"Class distribution plot saved: {file_path}")


    # 2. Plot Top Feature Frequency by Class
    def plot_feature_frequency_by_class(
        self, data, target_column, top_n=10
    ):

        feature_data = data.drop(
            columns=[target_column, "Active_Feature_Count"],
            errors="ignore"
        )

        # Calculate average feature occurrence in each class
        class_means = data.groupby(target_column)[
            feature_data.columns
        ].mean()

        # Select the most frequently occurring features
        top_features = (
            class_means.max()
            .nlargest(top_n)
            .index
        )

        plot_data = class_means[top_features].T

        ax = plot_data.plot(
            kind="bar",
            figsize=(14, 6)
        )

        ax.set_title("Top Feature Frequency by Class")
        ax.set_xlabel("Android Features")
        ax.set_ylabel("Feature Occurrence Rate")
        ax.legend(title="Class")

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        file_path = os.path.join(
            self.output_dir,
            "feature_frequency_by_class.png"
        )

        plt.savefig(file_path, dpi=300)
        plt.show()
        plt.close()

        print(f"Feature frequency plot saved: {file_path}")


    # 3. Plot Feature Correlation Heatmap
    def plot_feature_correlation(
        self, data, target_column, top_n=15
    ):

        feature_data = data.drop(
            columns=[target_column, "Active_Feature_Count"],
            errors="ignore"
        )

        # Convert binary target labels into numeric values
        target = pd.factorize(data[target_column])[0]

        # Calculate feature correlation with target
        correlations = feature_data.corrwith(
            pd.Series(target, index=data.index)
        ).abs()

        # Select features most strongly associated with target
        top_features = correlations.nlargest(top_n).index

        # Create correlation matrix
        correlation_data = feature_data[
            top_features
        ].copy()

        correlation_data[target_column] = target

        correlation_matrix = correlation_data.corr()

        plt.figure(figsize=(12, 9))

        sns.heatmap(
            correlation_matrix,
            cmap="coolwarm",
            annot=False,
            linewidths=0.5
        )

        plt.title("Top Android Feature Correlations")
        plt.tight_layout()

        file_path = os.path.join(
            self.output_dir,
            "feature_correlation.png"
        )

        plt.savefig(file_path, dpi=300)
        plt.show()
        plt.close()

        print(f"Feature correlation plot saved: {file_path}")


    # 4. Plot Confusion Matrix
    def plot_confusion_matrix(
        self, y_true, y_pred, model_name,
        class_names=None
    ):

        cm = confusion_matrix(y_true, y_pred)

        if class_names is None:
            class_names = sorted(
                set(y_true) | set(y_pred)
            )

        plt.figure(figsize=(7, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names
        )

        plt.title(f"Confusion Matrix - {model_name}")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")

        plt.tight_layout()

        file_path = os.path.join(
            self.output_dir,
            f"confusion_matrix_{model_name.replace(' ', '_')}.png"
        )

        plt.savefig(file_path, dpi=300)
        plt.show()
        plt.close()

        print(f"Confusion matrix saved: {file_path}")


    # 5. Plot Model Comparison
    def plot_model_comparison(
        self, comparison_data,
        model_column="Model"
    ):

        required_columns = [
            model_column, "Accuracy", "F1-Score"
        ]

        for column in required_columns:
            if column not in comparison_data.columns:
                raise ValueError(
                    f"Missing column: {column}"
                )

        plot_data = comparison_data.set_index(
            model_column
        )[["Accuracy", "F1-Score"]]

        ax = plot_data.plot(
            kind="bar",
            figsize=(12, 6),
            ylim=(0, 1)
        )

        ax.set_title("Model Performance Comparison")
        ax.set_xlabel("Machine Learning Models")
        ax.set_ylabel("Score")
        ax.legend(title="Evaluation Metrics")

        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()

        file_path = os.path.join(
            self.output_dir,
            "model_comparison.png"
        )

        plt.savefig(file_path, dpi=300)
        plt.show()
        plt.close()

        print(f"Model comparison plot saved: {file_path}")