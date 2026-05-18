"""Quick repository smoke test.

This script verifies that the public MPT package, the canonical paper runner,
and the main experiment runner imports are wired together correctly. It does
not reproduce the full 48-dataset experiment.
"""

import importlib
import sys
from pathlib import Path

import torch

from mpt import MPT as PackageMPT
from mpt import MultiPerspectiveLoss


def check_package_forward() -> None:
    model = PackageMPT(
        n_features=5,
        n_classes=3,
        task_type="classification",
        embed_dim=16,
    )
    x = torch.randn(8, 5)
    y = torch.randint(0, 3, (8,))
    out = model(x, training=True)
    loss, _ = MultiPerspectiveLoss()(out, y, "classification")
    assert out["new_features"].shape == (8, 4)
    assert out["selection_mask"].shape == (8, 4)
    assert torch.isfinite(loss)
    print("package_forward_ok")


def check_paper_runner_equivalence() -> None:
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "paper_mpt"))
    try:
        from run_all import MPT as CanonicalMPT

        for task_type, n_features, n_classes in [
            ("classification", 7, 3),
            ("regression", 6, 1),
        ]:
            torch.manual_seed(123)
            paper_model = CanonicalMPT(
                n_features=n_features,
                n_classes=n_classes,
                task_type=task_type,
                max_groups=4,
                embed_dim=16,
            )
            torch.manual_seed(123)
            package_model = PackageMPT(
                n_features=n_features,
                n_classes=n_classes,
                task_type=task_type,
                max_groups=4,
                embed_dim=16,
            )
            package_model.load_state_dict(paper_model.state_dict(), strict=True)
            x = torch.randn(12, n_features)
            torch.manual_seed(999)
            paper_out = paper_model(x, training=True)
            torch.manual_seed(999)
            package_out = package_model(x, training=True)
            assert torch.allclose(
                paper_out["final_predictions"],
                package_out["final_predictions"],
                atol=1e-6,
            )
            assert torch.allclose(
                paper_out["new_features"],
                package_out["new_features"],
                atol=1e-6,
            )
            assert torch.allclose(
                paper_out["selection_mask"],
                package_out["selection_mask"],
                atol=1e-6,
            )
    finally:
        sys.path.pop(0)
    print("paper_runner_equivalence_ok")


def check_runner_imports() -> None:
    for module_name in ["run_mpt_tuned", "run_difer", "run_caafe"]:
        importlib.import_module(module_name)
        print(f"import_ok {module_name}")


def main() -> None:
    check_package_forward()
    check_paper_runner_equivalence()
    check_runner_imports()
    print("smoke_test_ok")


if __name__ == "__main__":
    main()
