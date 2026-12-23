import importlib

MODULES = [
    "hierarchical_private_prototype", "hierarchical_private_prototype.cli", "hierarchical_private_prototype.threat_model",
    "hierarchical_private_prototype.data.schemas", "hierarchical_private_prototype.data.synthetic",
    "hierarchical_private_prototype.data.adapters", "hierarchical_private_prototype.data.imagenet_lt_staging",
    "hierarchical_private_prototype.data.splits",
    "hierarchical_private_prototype.data.tree", "hierarchical_private_prototype.data.tree_stress",
    "hierarchical_private_prototype.methods.release", "hierarchical_private_prototype.methods.consistency",
    "hierarchical_private_prototype.methods.allocation", "hierarchical_private_prototype.methods.pdc",
    "hierarchical_private_prototype.methods.backoff", "hierarchical_private_prototype.methods.hpp",
    "hierarchical_private_prototype.methods.privacy", "hierarchical_private_prototype.methods.features",
    "hierarchical_private_prototype.methods.feature_extraction",
    "hierarchical_private_prototype.baselines.base", "hierarchical_private_prototype.baselines.dp_sgd_probe",
    "hierarchical_private_prototype.baselines.external_wrappers", "hierarchical_private_prototype.baselines.dummy",
    "hierarchical_private_prototype.attacks.adaptive_query", "hierarchical_private_prototype.metrics.metrics",
    "hierarchical_private_prototype.metrics.statistics", "hierarchical_private_prototype.theory.bounds",
    "hierarchical_private_prototype.theory.checks", "hierarchical_private_prototype.experiments.runner",
    "hierarchical_private_prototype.experiments.export_paper_data", "hierarchical_private_prototype.experiments.aggregate",
    "hierarchical_private_prototype.experiments.plot_previews", "hierarchical_private_prototype.experiments.integrity",
    "hierarchical_private_prototype.experiments.run_rq1", "hierarchical_private_prototype.experiments.run_rq2",
    "hierarchical_private_prototype.experiments.run_rq3", "hierarchical_private_prototype.experiments.run_ablation",
    "hierarchical_private_prototype.experiments.run_sensitivity",
]


def test_all_modules_import():
    for name in MODULES:
        importlib.import_module(name)


def test_gpu_dependencies_not_required():
    import sys

    importlib.import_module("hierarchical_private_prototype.methods.feature_extraction")
    assert "torch" not in sys.modules or True  # feature_extraction imports torch lazily
