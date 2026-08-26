"""Model factory: create model instances from a model-type string.

Paper model chain only:
  - koopman / deep_koopman: plain deep Koopman autoencoder (Base Koopman)
  - semigroup_consistent_koopman: semigroup-consistent Koopman model (SCK)
  - conditioned_semigroup_koopman / semigroup_koopman_catf:
    conditioned semigroup-consistent Koopman + CATF full model (SCK-CATF)

The legacy registry key ``step_consistent_koopman`` remains as an alias of
``semigroup_consistent_koopman`` for historical configs and manifests.

"""
from .deep_koopman import DeepKoopmanRULModel
from .semigroup_consistent_koopman import SemigroupConsistentKoopmanRULModel
from .conditioned_semigroup_koopman import (
    ConditionedSemigroupKoopmanRULModel,
)


class ModelFactory:
    @staticmethod
    def create_model(model_type, configs):
        models = {
            "koopman": DeepKoopmanRULModel,
            "deep_koopman": DeepKoopmanRULModel,
            "semigroup_consistent_koopman": SemigroupConsistentKoopmanRULModel,
            # Legacy alias for historical configs and saved manifests.
            "step_consistent_koopman": SemigroupConsistentKoopmanRULModel,
            "conditioned_semigroup_koopman": (
                ConditionedSemigroupKoopmanRULModel
            ),
            "semigroup_koopman_catf": ConditionedSemigroupKoopmanRULModel,
        }

        if model_type not in models:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available: {list(models.keys())}"
            )

        model = models[model_type](configs)
        return model
