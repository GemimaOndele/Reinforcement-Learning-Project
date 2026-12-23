"""Tests R4 : métriques, statistiques appariées, perturbations et boucle d'évaluation."""
import numpy as np
import pytest

from src.evaluation.metrics import (
    agreement_table, bootstrap_accuracy_delta, classification_metrics, mcnemar_exact, wilson_interval,
)
from src.evaluation.perturbations import PERTURBATIONS, PerturbedImages, apply_perturbation, condition_grid
from src.evaluation.runner import crop_box, evaluate_images, grid_boxes, summarize

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


def test_classification_metrics_matches_hand_computation():
    truth = [0, 0, 1, 1, 2, 2]
    preds = [0, 1, 1, 1, 2, 0]
    m = classification_metrics(truth, preds, CLASSES[:3])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["buildings"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["forest"]["recall"] == pytest.approx(1.0)
    assert m["confusion_matrix"][2] == [1, 0, 1]
    lo, hi = m["accuracy_ci95"]
    assert lo < 4 / 6 < hi


def test_classification_metrics_rejects_bad_input():
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0], CLASSES)
    with pytest.raises(ValueError):
        classification_metrics([0, 7], [0, 1], CLASSES)


def test_wilson_interval_bounds():
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    lo, hi = wilson_interval(2791, 3000)
    assert 0.92 < lo < 0.9303 < hi < 0.94


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    # Binomiale(10, 0.5) : P(X<=1) = 11/1024, bilatéral = 22/1024
    assert mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
    assert mcnemar_exact(0, 3000) < 1e-300 or mcnemar_exact(0, 3000) == 0.0


def test_agreement_and_bootstrap_are_paired():
    truth = np.array([0, 1, 2, 3, 4, 5] * 20)
    a = truth.copy()
    b = truth.copy()
    b[:12] = (b[:12] + 1) % 6
    table = agreement_table(truth, a, b)
    assert table == {"both_correct": 108, "only_a_correct": 12, "only_b_correct": 0, "both_wrong": 0}
    boot = bootstrap_accuracy_delta(truth, a, b, n_resamples=500, seed=1)
    assert boot["delta"] == pytest.approx(-0.1)
    assert boot["ci95"][0] < -0.1 < boot["ci95"][1] < 0


@pytest.mark.parametrize("name,severity", [c for c in condition_grid() if c[0] != "clean"])
def test_perturbations_are_deterministic_and_shape_preserving(name, severity):
    image = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)
    one = apply_perturbation(image, name, severity, seed=3, index=7)
    two = apply_perturbation(image, name, severity, seed=3, index=7)
    assert one.shape == image.shape and one.dtype == np.uint8
    assert np.array_equal(one, two)
    assert not np.array_equal(one, image)


def test_clean_is_identity_and_unknown_rejected():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    assert np.array_equal(apply_perturbation(image, "clean", None, seed=0, index=0), image)
    with pytest.raises(ValueError):
        apply_perturbation(image, "fog", 1.0, seed=0, index=0)
    with pytest.raises(ValueError):
        condition_grid(["fog"])
    assert set(PERTURBATIONS) >= {"blur", "brightness", "occlusion", "distractor"}


def test_perturbed_images_sequence():
    base = [np.full((20, 20, 3), 200, dtype=np.uint8)] * 3
    seq = PerturbedImages(base, "brightness", 0.5, seed=0)
    assert len(seq) == 3
    assert int(seq[1].max()) == 100
    assert len(seq[0:2]) == 2


def test_crop_and_grid_boxes_stay_in_bounds():
    for mode in ("center", "random"):
        x0, y0, x1, y1 = crop_box(150, 100, 0.75, mode=mode, seed=4)
        assert 0 <= x0 < x1 <= 150 and 0 <= y0 < y1 <= 100
    boxes = grid_boxes(150, 150)
    assert len(boxes) == 19 and boxes[0] == (0, 0, 150, 150)
    assert all(0 <= b[0] < b[2] <= 150 and 0 <= b[1] < b[3] <= 150 for b in boxes)


class _FakeEnv:
    """Environnement minimal : STOP immédiat, sans labels (comme à l'évaluation)."""

    labels = None

    def __init__(self, images, predict):
        self.images, self.predict = images, predict

    def reset(self, seed=None, options=None):
        self.image = np.asarray(self.images[options["image_index"]])
        h, w = self.image.shape[:2]
        self.box = crop_box(w, h, 0.75, mode="center")
        return self.image, {}

    def step(self, action):
        probs = self.predict(self.image)
        info = {"classifier_probabilities": probs, "best_window_xyxy": self.box, "step": 1,
                "stop_reason": "agent_stop", "trajectory": [{"action": "reset"}, {"action": "stop"}]}
        return self.image, 0.1, True, False, info


def _predict_from_mean_colour(image):
    # Classe = canal dominant (0, 1, 2) : déterministe et testable.
    means = np.asarray(image, dtype=float).reshape(-1, 3).mean(axis=0)
    probs = np.full(6, 0.01)
    probs[int(means.argmax())] = 1.0
    return probs / probs.sum()


def test_evaluate_and_summarize_end_to_end():
    images, labels = [], []
    for k in range(9):
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        img[..., k % 3] = 200
        images.append(img)
        labels.append(k % 3)
    labels[0] = 5  # une erreur volontaire pour toutes les méthodes
    records = evaluate_images(
        images, predict=_predict_from_mean_colour, act=lambda obs: 5,
        make_env=lambda imgs: _FakeEnv(imgs, _predict_from_mean_colour),
        labels=labels, with_grid=True,
    )
    assert len(records) == 9
    summary = summarize(records, labels, CLASSES, seed=0)
    assert set(summary["methods"]) == {"full_image", "center_crop", "random_crop", "reinforce",
                                       "max_confidence_grid", "oracle_grid"}
    assert summary["methods"]["full_image"]["accuracy"] == pytest.approx(8 / 9)
    assert summary["methods"]["reinforce"]["mean_steps"] == 1.0
    assert summary["methods"]["reinforce"]["stop_reasons"] == {"agent_stop": 9}
    assert summary["methods"]["reinforce"]["changed_final_roi_fraction"] == pytest.approx(1.0)
    assert summary["methods"]["reinforce"]["changed_final_roi_images"] == 9
    assert summary["methods"]["reinforce"]["changed_final_roi_accuracy"] == pytest.approx(8 / 9)
    assert summary["paired_vs_full_image"]["reinforce"]["mcnemar_p"] == 1.0
    assert "NON déployable" in summary["methods"]["oracle_grid"]["note"]


def test_evaluation_refuses_labelled_env_and_oracle_without_labels():
    class Labelled(_FakeEnv):
        labels = [0]

    images = [np.zeros((10, 10, 3), dtype=np.uint8)]
    with pytest.raises(RuntimeError):
        evaluate_images(images, predict=_predict_from_mean_colour, act=lambda o: 5,
                        make_env=lambda imgs: Labelled(imgs, _predict_from_mean_colour))
    with pytest.raises(ValueError):
        evaluate_images(images, predict=_predict_from_mean_colour, act=None, make_env=None, with_grid=True)


def test_plots_write_files(tmp_path):
    from src.evaluation import plots
    labels = [0, 1, 2, 0, 1, 2]
    images = [np.full((30, 30, 3), 0, dtype=np.uint8) for _ in labels]
    for img, lab in zip(images, labels):
        img[..., lab] = 220
    records = evaluate_images(images, predict=_predict_from_mean_colour, act=lambda o: 5,
                              make_env=lambda imgs: _FakeEnv(imgs, _predict_from_mean_colour))
    summary = summarize(records, labels, CLASSES)
    rows = [{"condition": "clean", "method": m, "accuracy": v["accuracy"],
             "delta_vs_full": 0.0, "delta_ci_low": 0.0, "delta_ci_high": 0.0}
            for m, v in summary["methods"].items()]
    for path in (
        plots.plot_method_comparison(summary, tmp_path / "a.png"),
        plots.plot_confusions(summary, tmp_path / "b.png"),
        plots.plot_robustness(rows, tmp_path / "c.png"),
        plots.plot_delta_vs_cnn(rows, tmp_path / "d.png"),
        plots.plot_action_histogram(records, tmp_path / "e.png"),
    ):
        assert path.is_file() and path.stat().st_size > 1000
