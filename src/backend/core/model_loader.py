"""
core/model_loader.py — Model and Artifact Registry Loader
=========================================================
Loads and caches verified Stage 6 models, Stage 7 calibrators,
preprocessing metadata, and TreeExplainer instances.
"""

import pickle
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from src.backend.core.config import settings
from src.backend.core.logging_config import logger


class _NativeTreeSHAPExplainer:
    """
    Exact tree_path_dependent TreeSHAP wrapper using native LightGBM/CatBoost/XGBoost
    C++ engines when the `shap` Python package cannot be imported (e.g., restricted
    Windows environments blocking unrelated sklearn HistGradientBoosting DLLs).
    """

    def __init__(self, model_id: str, model: Any, feature_names: List[str]):
        self.model_id = model_id
        self.model = model
        self.feature_names = feature_names
        self._expected_value: Optional[float] = None
        if feature_names:
            dummy = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
            self.shap_values(dummy)

    def _compute_contrib(self, X_df: pd.DataFrame) -> np.ndarray:
        mid = self.model_id.lower()
        if "lightgbm" in mid:
            contrib = np.asarray(self.model.predict(X_df, pred_contrib=True), dtype=np.float64)
        elif "catboost" in mid:
            import catboost
            contrib = np.asarray(
                self.model.get_feature_importance(catboost.Pool(X_df), type="ShapValues"),
                dtype=np.float64,
            )
        elif "xgboost" in mid:
            import xgboost as xgb
            contrib = np.asarray(
                self.model.get_booster().predict(xgb.DMatrix(X_df), pred_contribs=True),
                dtype=np.float64,
            )
        else:
            raise RuntimeError(f"Native TreeSHAP unsupported for model '{self.model_id}'.")

        if contrib.ndim == 1:
            contrib = contrib.reshape(1, -1)
        return contrib

    def shap_values(self, X_df: pd.DataFrame) -> np.ndarray:
        contrib = self._compute_contrib(X_df)
        self._expected_value = float(contrib[0, -1])
        return contrib[:, :-1]

    @property
    def expected_value(self) -> float:
        return float(self._expected_value if self._expected_value is not None else 0.0)


class ModelRegistry:
    """Singleton registry holding in-memory models, calibrators, and explainers."""

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._calibrators: Dict[str, Any] = {}
        self._explainers: Dict[str, Any] = {}
        self._feature_names_app: List[str] = []
        self._feature_names_combined: List[str] = []
        self._preprocessing_metadata: Dict[str, Any] = {}
        self._feature_mapping: Dict[str, Any] = {}
        self._is_initialized: bool = False

    def initialize(self) -> None:
        """Loads all artifacts into memory."""
        if self._is_initialized:
            return

        logger.info("Initializing ModelRegistry from disk artifacts...")

        # 1. Load feature names
        with open(settings.FEATURE_NAMES_APP_PATH, "r", encoding="utf-8") as f:
            self._feature_names_app = json.load(f)
        with open(settings.FEATURE_NAMES_COMBINED_PATH, "r", encoding="utf-8") as f:
            self._feature_names_combined = json.load(f)
        logger.info(
            f"Loaded feature sets: {len(self._feature_names_app)} app features, "
            f"{len(self._feature_names_combined)} combined features"
        )

        # 2. Load preprocessing metadata & categorical mappings
        with open(settings.PREPROCESSING_METADATA_PATH, "r", encoding="utf-8") as f:
            self._preprocessing_metadata = json.load(f)
        with open(settings.FEATURE_MAPPING_PATH, "r", encoding="utf-8") as f:
            self._feature_mapping = json.load(f)

        # 3. Load models and calibrators defined in settings
        for model_id, meta in settings.AVAILABLE_MODELS.items():
            model_path = settings.MODELS_DIR / meta["model_file"]
            if not model_path.exists():
                logger.error(f"Model file missing: {model_path}")
                continue
            with open(model_path, "rb") as f:
                self._models[model_id] = pickle.load(f)
            logger.info(f"Loaded model: {model_id} ({meta['name']})")

            # Load matching calibrator
            cal_file = meta.get("calibrator_file")
            if cal_file:
                cal_path = settings.CONFIGS_DIR / cal_file
                if cal_path.exists():
                    with open(cal_path, "rb") as f:
                        self._calibrators[model_id] = pickle.load(f)
                    logger.info(f"Loaded calibrator for {model_id}: {cal_file}")
                else:
                    logger.warning(f"Calibrator file missing: {cal_path}")

        self._is_initialized = True
        logger.info("ModelRegistry successfully initialized.")

    def get_model(self, model_id: str) -> Any:
        if not self._is_initialized:
            self.initialize()
        if model_id not in self._models:
            raise KeyError(f"Model '{model_id}' is not loaded or does not exist.")
        return self._models[model_id]

    def get_calibrator(self, model_id: str) -> Optional[Any]:
        if not self._is_initialized:
            self.initialize()
        return self._calibrators.get(model_id)

    def get_explainer(self, model_id: str) -> Any:
        """Returns or creates a cached TreeExplainer for the requested model."""
        if not self._is_initialized:
            self.initialize()
        if model_id not in self._explainers:
            model = self.get_model(model_id)
            logger.info(f"Instantiating TreeExplainer for {model_id}...")
            try:
                import shap
                self._explainers[model_id] = shap.TreeExplainer(
                    model, feature_perturbation="tree_path_dependent"
                )
            except (ImportError, OSError) as exc:
                logger.warning(
                    f"Falling back to native C++ TreeSHAP engine for {model_id} "
                    f"(shap import failed: {exc})"
                )
                meta = settings.AVAILABLE_MODELS.get(model_id, {})
                fnames = (
                    self._feature_names_combined
                    if meta.get("feature_group") == "combined"
                    else self._feature_names_app
                )
                self._explainers[model_id] = _NativeTreeSHAPExplainer(model_id, model, fnames)
        return self._explainers[model_id]

    @property
    def feature_names_app(self) -> List[str]:
        if not self._is_initialized:
            self.initialize()
        return self._feature_names_app

    @property
    def feature_names_combined(self) -> List[str]:
        if not self._is_initialized:
            self.initialize()
        return self._feature_names_combined

    @property
    def preprocessing_metadata(self) -> Dict[str, Any]:
        if not self._is_initialized:
            self.initialize()
        return self._preprocessing_metadata

    @property
    def feature_mapping(self) -> Dict[str, Any]:
        if not self._is_initialized:
            self.initialize()
        return self._feature_mapping

    @property
    def is_ready(self) -> bool:
        return self._is_initialized and len(self._models) > 0


model_registry = ModelRegistry()
