"""
tests/test_eval_scripts_wire_class_policy.py
------------------------------------------------
Regression test for a specific bug class: a script constructing
DeerDataset directly (instead of going through
training/dataset_builder.py) forgets to pass class_policy, silently
falling back to the default policy (only class 0 = deer).

This bit evaluate.py and notebooks/03_evaluate.ipynb: training used
build_dataloaders() (correct), but test-set evaluation built its own
DeerDataset without class_policy, so real roe-deer (class 2) ground
truth was dropped from the test set -- making correctly detected
roe-deer count as false positives instead of true positives.

This test doesn't run the scripts (that needs real data/a checkpoint);
it statically checks the source for the specific pattern that caused
the bug, so a future edit can't reintroduce it unnoticed.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def test_evaluate_py_passes_class_policy_to_test_dataset():
    src = (PROJECT_ROOT / "evaluate.py").read_text(encoding="utf-8")
    assert "from data.class_policy import ClassPolicy" in src, (
        "evaluate.py no longer imports ClassPolicy -- if DeerDataset() "
        "is still constructed directly here, test-set ground truth "
        "will silently drop any class not in the default policy."
    )
    assert "class_policy=class_policy" in src, (
        "evaluate.py's DeerDataset(...) call no longer passes "
        "class_policy= -- this is the exact bug that dropped roe-deer "
        "ground truth from test-set evaluation. See module docstring."
    )


def _notebook_code(nb_name: str) -> str:
    import json
    nb_path = PROJECT_ROOT / "notebooks" / nb_name
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell["cell_type"] == "code"
    )


def test_evaluate_notebook_passes_class_policy_to_test_dataset():
    full_source = _notebook_code("03_evaluate.ipynb")
    assert "ClassPolicy" in full_source, (
        "03_evaluate.ipynb no longer references ClassPolicy."
    )
    assert "class_policy=class_policy" in full_source, (
        "03_evaluate.ipynb's DeerDataset(...) call for the test set no "
        "longer passes class_policy= -- same bug as evaluate.py, see "
        "module docstring."
    )


def test_anchor_notebook_passes_class_policy():
    """
    The anchor k-means notebook hit the same bug in July 2026: without
    class_policy, DeerDataset's default policy dropped every roe-deer
    (class 2) box, so anchors were computed on a biased subset of the
    data and nobody noticed beyond a console warning.
    """
    full_source = _notebook_code("02_anchor_kmeans.ipynb")
    assert "ClassPolicy" in full_source, (
        "02_anchor_kmeans.ipynb no longer references ClassPolicy."
    )
    assert "class_policy=class_policy" in full_source, (
        "02_anchor_kmeans.ipynb's DeerDataset(...) call no longer "
        "passes class_policy= -- anchors would silently exclude "
        "roe-deer boxes again."
    )


def test_prepare_and_train_passes_every_split_setting():
    """
    Regression test for a silently-ignored config knob: prepare_and_train
    called split_dataset without max_images_per_group, so the documented
    data.max_images_per_group setting did nothing and every split used
    the function default of 30 instead. Same bug class as the missing
    class_policy above -- a config option that exists, is documented,
    and is never read.
    """
    src = (PROJECT_ROOT / "prepare_and_train.py").read_text(encoding="utf-8")
    call_start = src.index("split_dataset(")
    call = src[call_start:src.index(")", src.index("class_policy=", call_start))]
    for kwarg in ("images_dir=", "labels_dir=", "output_dir=", "val_split=",
                  "test_split=", "filter_grayscale=", "max_images_per_group=",
                  "pin_policy=", "class_policy="):
        assert kwarg in call, (
            f"split_dataset() is called without {kwarg} -- that setting "
            f"will silently fall back to the function default."
        )
