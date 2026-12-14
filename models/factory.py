"""Model factory for the final RATK backbone.

Only the contractive Koopman backbone used by RATK is registered.  The RATK
trend module and joint model are defined in ``models/ratk.py``.
"""

from .ratk import ContractiveKoopmanBackbone


class ModelFactory:
    @staticmethod
    def create_model(model_type, configs):
        if model_type not in {"ratk_backbone", "ssck"}:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                "Only the RATK contractive Koopman backbone is available."
            )
        model = ContractiveKoopmanBackbone(configs)
        print(
            f"Created RATK backbone with "
            f"{sum(p.numel() for p in model.parameters())} parameters"
        )
        return model
