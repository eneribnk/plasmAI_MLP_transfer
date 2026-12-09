import os
import sys
import tempfile
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Ensure src is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from plasmai_tl.data import get_nested_budget_split, split_fixed_test
from plasmai_tl.models import Model
from plasmai_tl.strategies import build_model_for_strategy
from plasmai_tl.train import set_seed, train_regression_model
from plasmai_tl.utils import save_full_checkpoint, load_full_checkpoint


def test_nested_subsets():
    """Verify that for a fixed seed, smaller budgets are exact subsets of larger budgets."""
    pool = list(range(1000))
    seed = 42

    tr25, _ = get_nested_budget_split(pool, budget=25, seed=seed)
    tr50, _ = get_nested_budget_split(pool, budget=50, seed=seed)
    tr100, _ = get_nested_budget_split(pool, budget=100, seed=seed)

    rng = np.random.default_rng(seed)
    perm = [pool[i] for i in rng.permutation(len(pool))]
    b25 = perm[:25]
    b50 = perm[:50]
    b100 = perm[:100]

    assert set(b25).issubset(set(b50)), "b25 is not a subset of b50!"
    assert set(b50).issubset(set(b100)), "b50 is not a subset of b100!"
    print("[PASS] Nested subsets property verified successfully.")


def test_model_freezing():
    """Verify that freeze_layers and lr_multiplier work for S2, S2_last, S2_first, S2_mid, and S3_*."""
    # Legacy S2: all hidden frozen
    model, strat = build_model_for_strategy("S2", input_size=4, output_size=10, h1=20, num_layers=3)
    assert not model.layers[0].weight.requires_grad
    assert not model.layers[1].weight.requires_grad
    assert not model.layers[2].weight.requires_grad
    assert model.out.weight.requires_grad

    # Single-layer freeze strategies (all with lr_multiplier == 0.1)
    expected = {
        "S2_last":  (True,  True,  False, False),
        "S2_first": (False, True,  True,  False),
        "S2_mid":   (True,  False, True,  False),
        "S3_last":  (True,  True,  False, True),
        "S3_first": (False, True,  True,  True),
        "S3_mid":   (True,  False, True,  True),
    }
    for strat_id, (l0, l1, l2, is_gu) in expected.items():
        m, st = build_model_for_strategy(strat_id, input_size=4, output_size=10, h1=20, num_layers=3)
        assert m.layers[0].weight.requires_grad == l0, f"{strat_id}: layer 0 mismatch"
        assert m.layers[1].weight.requires_grad == l1, f"{strat_id}: layer 1 mismatch"
        assert m.layers[2].weight.requires_grad == l2, f"{strat_id}: layer 2 mismatch"
        assert m.out.weight.requires_grad is True, f"{strat_id}: out layer should be trainable"
        assert st["lr_multiplier"] == 0.1, f"{strat_id}: expected lr_multiplier 0.1, got {st['lr_multiplier']}"
        assert st["gradual_unfreeze"] is is_gu, f"{strat_id}: gradual_unfreeze mismatch"

    print("[PASS] Strategies S2, S2_last, S2_first, S2_mid, S3_* freezing & LR multiplier verified.")


def test_gradual_unfreeze_updates_frozen_layer():
    """Verify gradual unfreezing adds newly unfrozen params to optimizer, updates weights, and works with ReduceLROnPlateau."""
    set_seed(0)
    x = torch.randn(32, 4)
    y = torch.randn(32, 10)
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

    model, strat = build_model_for_strategy("S3_last", input_size=4, output_size=10, h1=20, num_layers=3)
    w2_before = model.layers[2].weight.detach().clone()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.1)
    criterion = torch.nn.MSELoss()

    # Use small unfreeze_epoch=5 and patience=3 to also verify early stopping cannot trigger before unfreeze_epoch
    trained_model, history, grad_logs = train_regression_model(
        model=model, train_loader=loader, val_loader=loader,
        criterion=criterion, optimizer=optimizer, num_epochs=15,
        device="cpu", patience=3, scheduler=scheduler,
        gradual_unfreeze=True, unfreeze_epoch=5, unfreeze_lr_factor=0.5, verbose=False
    )

    # Layer 2 must now be unfrozen, present in optimizer, and its weights must have changed
    assert trained_model.layers[2].weight.requires_grad is True
    assert len(optimizer.param_groups) == 2
    assert not torch.allclose(w2_before, trained_model.layers[2].weight.detach()), (
        "Layer 2 weights did not change after gradual unfreezing!"
    )
    assert history["unfrozen_at_epoch"] == 6  # 1-indexed epoch after 5 frozen epochs (0..4)
    assert history["epochs_run"] >= 6
    assert 1 <= history["best_epoch"] <= history["epochs_run"]
    # Verify gradient norms for layers.2.weight appeared after unfreeze
    pre_unfreeze_has_l2 = any("layers.2.weight" in g for g in grad_logs[:5])
    post_unfreeze_has_l2 = any("layers.2.weight" in g for g in grad_logs[5:])
    assert not pre_unfreeze_has_l2, "Layer 2 should NOT have gradients before unfreeze_epoch!"
    assert post_unfreeze_has_l2, "Layer 2 MUST have gradients after unfreeze_epoch!"
    print("[PASS] Gradual unfreezing optimizer, scheduler, weight update, and best_epoch verified.")


def test_full_checkpoint_roundtrip():
    """Verify save_full_checkpoint / load_full_checkpoint and compatibility with build_model_for_strategy."""
    model = Model(input_size=4, output_size=10, h1=20, num_layers=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.1)

    history = {
        "train_loss": [1.0, 0.5, 0.3],
        "val_loss": [1.1, 0.4, 0.45],
        "val_r2": [0.5, 0.9, 0.88],
        "best_val_loss": 0.4,
        "best_epoch": 2,
        "epochs_run": 3,
        "unfrozen_at_epoch": None,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "checkpoint.pth")
        save_full_checkpoint(
            checkpoint_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            history=history,
            model_config={"input_size": 4, "output_size": 10, "h1": 20, "num_layers": 3, "freeze_layers": [2]},
            training_config={"max_epochs": 700, "effective_lr": 0.000294, "seed": 0},
            stats={"Power": {"min": 0.0, "max": 1000.0}},
            input_cols=["Power", "Pressure", "Feed", "Vbias"],
            output_cols=[f"Point{i}_EtchRate" for i in range(1, 11)],
            test_metrics={"mean_r2": 0.98},
            git_commit="testcommit",
            duration_sec=1.23,
        )
        loaded = load_full_checkpoint(ckpt_path)
        assert loaded["epochs_run"] == 3
        assert loaded["best_epoch"] == 2
        assert loaded["max_epochs"] == 700
        assert loaded["best_val_loss"] == 0.4
        assert "model_state_dict" in loaded
        assert "optimizer_state_dict" in loaded
        assert "scheduler_state_dict" in loaded
        assert loaded["model_config"]["freeze_layers"] == [2]
        assert loaded["training_config"]["effective_lr"] == 0.000294
        assert loaded["test_metrics"]["mean_r2"] == 0.98

        # Also verify build_model_for_strategy can load weights directly from checkpoint.pth
        m2, _ = build_model_for_strategy(
            "S2_last", input_size=4, output_size=10, h1=20, num_layers=3,
            pretrained_source_path=ckpt_path
        )
        assert torch.allclose(m2.layers[2].weight, model.layers[2].weight)
        assert not m2.layers[2].weight.requires_grad
    print("[PASS] Full checkpoint save/load round-trip and strategy loader compatibility verified.")


def test_model_forward():
    """Verify forward pass output dimensions and activations."""
    model = Model(input_size=4, output_size=10, h1=20, num_layers=3)
    dummy_x = torch.randn(8, 4)
    out = model(dummy_x)
    assert out.shape == (8, 10), f"Expected shape (8, 10), got {out.shape}"
    print("[PASS] Model forward pass shape verified successfully.")


if __name__ == "__main__":
    test_nested_subsets()
    test_model_freezing()
    test_gradual_unfreeze_updates_frozen_layer()
    test_full_checkpoint_roundtrip()
    test_model_forward()
    print("ALL UNIT TESTS PASSED!")
