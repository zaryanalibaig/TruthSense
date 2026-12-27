import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class DataSetManager:

    def __init__(self, file_path, target_column,
                 test_size=0.20, random_state=42):

        self.file_path = file_path
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state

        self.data = None

        self.X = None
        self.y = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.preprocessor = None

        self.X_train_processed = None
        self.X_test_processed = None

        self.numeric_columns = []
        self.categorical_columns = []

    # 1. Load Dataset
    def load_dataset(self):

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        self.data = pd.read_csv(self.file_path)

        print("\nDataset Loaded Successfully!")
        print("Dataset Shape:", self.data.shape)

        return self.data

    # 2. Display Dataset Information
    def inspect_dataset(self):

        if self.data is None:
            raise ValueError("Load the dataset first!")

        print("\n========== DATASET INFORMATION ==========")

        print("\nFirst Five Rows:")
        print(self.data.head())

        print("\nDataset Shape:")
        print(self.data.shape)

        print("\nColumn Names:")
        print(self.data.columns.tolist())

        print("\nData Types:")
        print(self.data.dtypes)

        print("\nMissing Values:")
        print(self.data.isnull().sum())

        print("\nTotal Missing Values:")
        print(self.data.isnull().sum().sum())

        print("\nDuplicate Rows:")
        print(self.data.duplicated().sum())

        if self.target_column in self.data.columns:

            print("\nClass Distribution:")
            print(
                self.data[self.target_column].value_counts(
                    dropna=False
                )
            )

    # 3. Separate Features and Target
    def separate_features(self):

        if self.data is None:
            raise ValueError("Load the dataset first!")

        if self.target_column not in self.data.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found!"
            )

        # Remove rows having missing target values
        self.data = self.data.dropna(
            subset=[self.target_column]
        ).copy()

        # Features
        self.X = self.data.drop(
            columns=[self.target_column]
        )

        # Target
        self.y = self.data[self.target_column]

        # Replace infinite numerical values with NaN
        self.X = self.X.replace(
            [np.inf, -np.inf], np.nan
        )

        print("\nFeatures and Target Separated!")
        print("Features Shape:", self.X.shape)
        print("Target Shape:", self.y.shape)

        return self.X, self.y

    # 4. Split Dataset into Training and Testing
    def split_dataset(self):

        if self.X is None or self.y is None:
            self.separate_features()

        # Stratification preserves class proportions
        stratify_data = None

        class_counts = self.y.value_counts()

        if len(class_counts) > 1 and class_counts.min() >= 2:
            stratify_data = self.y

        try:
            (
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test
            ) = train_test_split(
                self.X,
                self.y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify_data
            )

        except ValueError:
            # Fallback for datasets where stratification
            # is not possible with the selected test size
            (
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test
            ) = train_test_split(
                self.X,
                self.y,
                test_size=self.test_size,
                random_state=self.random_state
            )

        print("\nDataset Split Successfully!")

        print("Training Features:", self.X_train.shape)
        print("Testing Features:", self.X_test.shape)

        print("Training Labels:", self.y_train.shape)
        print("Testing Labels:", self.y_test.shape)

        return (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        )

    # 5. Create Preprocessing Pipeline
    def create_preprocessor(self):

        if self.X_train is None:
            raise ValueError("Split the dataset first!")

        # Identify numerical columns
        self.numeric_columns = (
            self.X_train.select_dtypes(
                include=["number"]
            ).columns.tolist()
        )

        # Identify categorical columns
        self.categorical_columns = (
            self.X_train.select_dtypes(
                exclude=["number"]
            ).columns.tolist()
        )

        # Numerical preprocessing
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]
        )

        # Categorical preprocessing
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                ))
            ]
        )

        # Combine both pipelines
        transformers = []

        if self.numeric_columns:
            transformers.append(
                ("numeric", numeric_pipeline,
                 self.numeric_columns)
            )

        if self.categorical_columns:
            transformers.append(
                ("categorical", categorical_pipeline,
                 self.categorical_columns)
            )

        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        print("\nPreprocessing Pipeline Created!")

        print("Numerical Columns:", self.numeric_columns)
        print("Categorical Columns:", self.categorical_columns)

        return self.preprocessor

    # 6. Apply Preprocessing
    def preprocess_data(self):

        if self.X_train is None:
            self.split_dataset()

        if self.preprocessor is None:
            self.create_preprocessor()

        # Fit ONLY on training data
        self.X_train_processed = (
            self.preprocessor.fit_transform(
                self.X_train
            )
        )

        # Transform testing data using training parameters
        self.X_test_processed = (
            self.preprocessor.transform(
                self.X_test
            )
        )

        print("\nPreprocessing Completed!")

        print(
            "Processed Training Shape:",
            self.X_train_processed.shape
        )

        print(
            "Processed Testing Shape:",
            self.X_test_processed.shape
        )

        return (
            self.X_train_processed,
            self.X_test_processed
        )

    # 7. Complete Dataset Preparation
    def prepare_dataset(self):

        self.load_dataset()

        self.inspect_dataset()

        self.separate_features()

        self.split_dataset()

        self.preprocess_data()

        print("\nDataset is Ready for Model Training!")

        return (
            self.X_train_processed,
            self.X_test_processed,
            self.y_train,
            self.y_test
        )

    # 8. Get Processed Feature Names
    def get_feature_names(self):

        if self.preprocessor is None:
            raise ValueError("Preprocess the dataset first!")

        return self.preprocessor.get_feature_names_out()
