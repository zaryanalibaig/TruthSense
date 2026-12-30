import math
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import confusion_matrix

sns.set_theme(style="whitegrid")


class Visualizer:

    def __init__(self, output_dir="outputsclear", dataset_name=""):
        """Initialize the visualizer."""
        self.output_dir = output_dir
        self.dataset_name = dataset_name

        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

        print("Visualizer initialized successfully!")

    def _save_and_show(self, filename, label):
        """Save the current figure, display it, and close it."""
        file_path = os.path.join(self.output_dir, filename)
        plt.savefig(file_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"{label} saved: {file_path}")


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
        model_column="Model",
        metrics=None
    ):
        """Compare models across evaluation metrics."""
        if model_column not in comparison_data.columns and "model" in comparison_data.columns:
            model_column = "model"
            if metrics is None:
                metrics = ["test_accuracy", "precision", "recall", "f1"]

        metric_cols = list(metrics) if metrics is not None else ["Accuracy", "F1-Score"]
        required_columns = [model_column] + metric_cols

        for column in required_columns:
            if column not in comparison_data.columns:
                raise ValueError(
                    f"Missing column: {column}"
                )

        plot_data = comparison_data.set_index(
            model_column
        )[metric_cols]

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

        self._save_and_show("model_comparison.png", "Model comparison plot")

    # 6. Plot Missing Values
    def plot_missing_values(self, data):
        """Plot missing value counts per column."""
        missing = data.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        plt.figure(figsize=(10, 5))
        if missing.empty:
            plt.text(0.5, 0.5, "No missing values found", ha="center", va="center", fontsize=12)
            plt.axis("off")
            plt.title("Missing Values Summary")
        else:
            missing.plot(kind="bar", color="salmon")
            plt.title("Missing Values by Column")
            plt.xlabel("Column")
            plt.ylabel("Missing Count")
            plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        self._save_and_show("missing_values.png", "Missing values plot")

    # 7. Plot Class Balance
    def plot_class_balance(self, target_series, title="Class Distribution"):
        """Plot class balance from a target Series."""
        counts = target_series.value_counts()

        plt.figure(figsize=(8, 5))
        ax = sns.barplot(x=counts.index.astype(str), y=counts.values)
        for patch in ax.patches:
            height = patch.get_height()
            ax.annotate(
                f"{int(height):,}",
                (patch.get_x() + patch.get_width() / 2.0, height),
                ha="center", va="bottom", fontsize=9
            )
        plt.title(title)
        plt.xlabel("Class")
        plt.ylabel("Number of Samples")
        plt.tight_layout()

        self._save_and_show("class_balance.png", "Class balance plot")

    # 8. Plot Correlation Heatmap
    def plot_correlation_heatmap(self, data, top_n=20):
        """Plot a correlation heatmap for the top_n highest-variance numeric features."""
        numeric_data = data.select_dtypes(include="number")
        if numeric_data.shape[1] > top_n:
            top_cols = numeric_data.var().nlargest(top_n).index
            numeric_data = numeric_data[top_cols]

        corr = numeric_data.corr()

        plt.figure(figsize=(12, 9))
        sns.heatmap(corr, cmap="coolwarm", annot=False, linewidths=0.5)
        plt.title(f"Feature Correlation Heatmap (Top {len(corr.columns)})")
        plt.tight_layout()

        self._save_and_show("correlation_heatmap.png", "Correlation heatmap")

    # 9. Plot Feature Distributions
    def plot_feature_distributions(self, data, target_column, features):
        """Plot feature distributions split by target class."""
        if not features:
            return

        n_cols = 2
        n_rows = math.ceil(len(features) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

        for ax, col in zip(axes, features):
            sns.histplot(
                data=data, x=col, hue=target_column,
                bins=40, stat="density", common_norm=False,
                alpha=0.5, ax=ax
            )
            ax.set_title(col)

        for ax in axes[len(features):]:
            ax.set_visible(False)

        plt.suptitle("Feature Distributions by Class", y=1.02)
        plt.tight_layout()
        self._save_and_show("feature_distributions.png", "Feature distributions plot")

    # 10. Plot Outliers
    def plot_outliers(self, data, features):
        """Plot boxplots to visualize feature outliers."""
        if not features:
            return

        n_cols = 2
        n_rows = math.ceil(len(features) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
        axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

        for ax, col in zip(axes, features):
            sns.boxplot(x=data[col].dropna(), ax=ax)
            ax.set_title(f"Outliers: {col}")

        for ax in axes[len(features):]:
            ax.set_visible(False)

        plt.tight_layout()
        self._save_and_show("outliers.png", "Outliers plot")

    # 11. Plot All Confusion Matrices
    def plot_all_confusion_matrices(self, confusion_matrices, labels=None):
        """Plot all model confusion matrices in a single grid."""
        if not confusion_matrices:
            return

        n_models = len(confusion_matrices)
        n_cols = min(3, n_models)
        n_rows = math.ceil(n_models / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

        for ax, (model_name, cm) in zip(axes, confusion_matrices.items()):
            tick_labels = labels if labels is not None else list(range(cm.shape[0]))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=tick_labels, yticklabels=tick_labels, ax=ax
            )
            ax.set_title(model_name)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

        for ax in axes[n_models:]:
            ax.set_visible(False)

        plt.tight_layout()
        self._save_and_show("confusion_matrices.png", "Confusion matrices grid")

    # 12. Plot Train vs Test Performance
    def plot_train_vs_test(self, results_df, metric="accuracy"):
        """Plot training versus testing scores for each model."""
        if metric == "accuracy":
            train_col, test_col = "train_accuracy", "test_accuracy"
        elif metric == "f1":
            train_col, test_col = "train_f1", "f1"
        else:
            train_col, test_col = f"train_{metric}", f"test_{metric}"

        plot_data = results_df.set_index("model")[[train_col, test_col]]
        ax = plot_data.plot(kind="bar", figsize=(12, 6), ylim=(0, 1))
        ax.set_title(f"Train vs Test {metric.capitalize()}")
        ax.set_xlabel("Model")
        ax.set_ylabel(metric.capitalize())
        ax.legend(["Train", "Test"])
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()

        self._save_and_show(f"train_vs_test_{metric}.png", "Train vs test plot")

    # 13. Plot Decision Tree Depth Curve
    def plot_depth_curve(self, depth_df):
        """Plot training and testing accuracy across decision tree depths."""
        x_labels = [
            "None" if pd.isna(d) else str(int(d))
            for d in depth_df["max_depth"]
        ]

        plt.figure(figsize=(9, 5))
        plt.plot(x_labels, depth_df["train_accuracy"], marker="o", label="Train Accuracy")
        plt.plot(x_labels, depth_df["test_accuracy"], marker="s", label="Test Accuracy")
        plt.title("Decision Tree Depth Sweep")
        plt.xlabel("max_depth")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.tight_layout()

        self._save_and_show("depth_curve.png", "Depth curve plot")

    # 14. Plot Feature Importance
    def plot_feature_importance(self, importances, top_n=15, title="Feature Importance", fname="feature_importance.png"):
        """Plot top_n feature importances as a horizontal bar chart."""
        top_imp = importances.head(top_n).sort_values(ascending=True)

        plt.figure(figsize=(10, max(5, 0.4 * len(top_imp))))
        top_imp.plot(kind="barh")
        plt.title(title)
        plt.xlabel("Importance")
        plt.tight_layout()

        self._save_and_show(fname, "Feature importance plot")

    # 15. Plot False Positives and False Negatives
    def plot_fp_fn(self, fp_fn_df):
        """Plot false positives and false negatives per model."""
        plot_data = fp_fn_df.set_index("model")[["fp", "fn"]]
        ax = plot_data.plot(kind="bar", figsize=(12, 6))
        ax.set_title("False Positives vs False Negatives by Model")
        ax.set_xlabel("Model")
        ax.set_ylabel("Count")
        ax.legend(["False Positives (FP)", "False Negatives (FN)"])
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()

        self._save_and_show("fp_fn.png", "FP/FN plot")