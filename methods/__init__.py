"""
methods/__init__.py
===================

WPP-SE Methods Package

Contains:
- core_wpp_se: Main WPP-SE implementation (gates + projection)
- pruning: Magnitude and random pruning baselines
- factorization: Low-rank SVD factorization baseline
- knowledge_distil: Knowledge distillation baseline
- ablation: WPP-SE ablation studies
"""

from .core_wpp_se import (
    set_seed,
    HFInstrumentor,
    GateConfig,
    TrainConfig,
    SensitiveBasisBuilder,
    SensitiveProjector,
    ConformalCalibrator,
    train_privacy_preserving_cls,
    train_privacy_preserving_lm,
    evaluate_cls_accuracy,
    evaluate_lm_nll,
)

from .pruning import (
    PruningConfig,
    MagnitudePruner,
    RandomPruner,
    StructuredMagnitudePruner,
    run_pruning_baseline,
)

from .factorization import (
    FactorizationConfig,
    LowRankFactorizer,
    FactorizedModel,
    run_factorization_baseline,
)

from .knowledge_distil import (
    DistillationConfig,
    KnowledgeDistiller,
    run_distillation_baseline,
    get_student_config,
)

from .ablation import (
    AblationConfig,
    RandomGateInstrumentor,
    run_ablation_gates_only,
    run_ablation_projection_only,
    run_ablation_random_gates,
    run_ablation_no_privacy,
    run_all_ablations,
)

__all__ = [
    # Core
    'set_seed', 'HFInstrumentor', 'GateConfig', 'TrainConfig',
    'SensitiveBasisBuilder', 'SensitiveProjector', 'ConformalCalibrator',
    'train_privacy_preserving_cls', 'train_privacy_preserving_lm',
    'evaluate_cls_accuracy', 'evaluate_lm_nll',
    # Pruning
    'PruningConfig', 'MagnitudePruner', 'RandomPruner', 
    'StructuredMagnitudePruner', 'run_pruning_baseline',
    # Factorization
    'FactorizationConfig', 'LowRankFactorizer', 'FactorizedModel',
    'run_factorization_baseline',
    # Distillation
    'DistillationConfig', 'KnowledgeDistiller', 
    'run_distillation_baseline', 'get_student_config',
    # Ablation
    'AblationConfig', 'RandomGateInstrumentor',
    'run_ablation_gates_only', 'run_ablation_projection_only',
    'run_ablation_random_gates', 'run_ablation_no_privacy', 'run_all_ablations',
]
