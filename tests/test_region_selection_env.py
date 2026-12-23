import numpy as np
import pytest

pytest.importorskip("gymnasium")
from src.environment import Action, RegionSelectionEnv, load_images_from_class_folders


class FixedClassifier:
    def __init__(self, probabilities=None):
        self.probabilities = np.asarray(
            probabilities if probabilities is not None else [0.7, 0.06, 0.06, 0.06, 0.06, 0.06],
            dtype=np.float32,
        )

    def predict(self, image_rgb):
        assert image_rgb.shape == (224, 224, 3)
        assert image_rgb.dtype == np.uint8
        return self.probabilities


def make_env(**kwargs):
    images = [
        np.full((300, 400, 3), 120, dtype=np.uint8),
        np.full((240, 320, 3), 80, dtype=np.uint8),
    ]
    return RegionSelectionEnv(images, FixedClassifier(), **kwargs)


def test_reset_observation_and_spaces_follow_contract():
    env = make_env()
    observation, info = env.reset(seed=42, options={"image_index": 0})
    assert observation.shape == (224, 224, 3)
    assert observation.dtype == np.uint8
    assert env.observation_space.contains(observation)
    assert env.action_space.n == 6
    assert info["step"] == 0
    assert "label" not in info and "labels" not in info


def test_actions_are_clipped_to_image_boundaries():
    env = make_env()
    env.reset(seed=1, options={"image_index": 0})
    for action in [Action.LEFT, Action.UP, Action.LEFT, Action.UP, Action.RIGHT, Action.DOWN]:
        _, _, terminated, truncated, info = env.step(int(action))
        assert not terminated and not truncated
        x0, y0, x1, y1 = info["window_xyxy"]
        assert 0 <= x0 < x1 <= 400
        assert 0 <= y0 < y1 <= 300


def test_shrink_respects_minimum_window_size():
    env = make_env(min_window_ratio=0.25)
    env.reset(seed=1, options={"image_index": 0})
    for _ in range(8):
        _, _, _, _, info = env.step(int(Action.SHRINK))
    x0, y0, x1, y1 = info["window_xyxy"]
    assert x1 - x0 >= 100
    assert y1 - y0 >= 75


def test_stop_terminates_and_uses_label_only_for_training_reward():
    env = make_env(labels=[0, 1], reward_mode="label", terminal_bonus=0.2)
    env.reset(seed=1, options={"image_index": 0})
    _, reward, terminated, truncated, info = env.step(int(Action.STOP))
    assert terminated is True and truncated is False
    # No terminal bonus unless the selected crop beats the full image.
    assert reward == pytest.approx(-0.01)
    assert info["best_score"] == pytest.approx(info["baseline_score"])
    assert "label" not in info


def test_max_steps_truncates_without_terminating():
    env = make_env(max_steps=2)
    env.reset(seed=1, options={"image_index": 0})
    _, _, terminated, truncated, _ = env.step(int(Action.LEFT))
    assert not terminated and not truncated
    _, _, terminated, truncated, _ = env.step(int(Action.UP))
    assert not terminated and truncated


def test_validation_reward_does_not_require_or_expose_labels():
    env = make_env(reward_mode="confidence")
    env.reset(seed=1, options={"image_index": 0})
    _, reward, terminated, truncated, info = env.step(int(Action.STOP))
    assert terminated and not truncated
    assert np.isfinite(reward)
    assert "label" not in info


def test_invalid_classifier_output_is_rejected():
    images = [np.zeros((20, 20, 3), dtype=np.uint8)]
    env = RegionSelectionEnv(images, lambda image: [1.0, 0.0])
    with pytest.raises(ValueError, match="six class probabilities"):
        env.reset(seed=0)


def test_seed_makes_sampled_image_reproducible():
    env = make_env()
    env.reset(seed=123)
    first_index = env._image_index
    env.reset(seed=123)
    assert env._image_index == first_index


def test_class_folder_loader_uses_stable_alphabetical_labels(tmp_path):
    from PIL import Image

    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")
    for index, name in enumerate(names):
        folder = tmp_path / name
        folder.mkdir()
        Image.fromarray(np.full((8, 9, 3), index, dtype=np.uint8)).save(folder / "sample.png")
    images, labels = load_images_from_class_folders(tmp_path)
    assert len(images) == 6
    assert labels.tolist() == list(range(6))
    assert all(image.shape == (8, 9, 3) for image in images)


def test_validation_rejects_ground_truth_labels():
    with pytest.raises(ValueError, match="must not be supplied"):
        make_env(labels=[0, 1], reward_mode="confidence")


def test_environment_passes_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env

    check_env(make_env(), skip_render_check=True)


class DictClassifier:
    class_names = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

    def predict(self, image_rgb):
        return {
            "street": 0.05,
            "sea": 0.05,
            "mountain": 0.10,
            "glacier": 0.10,
            "forest": 0.20,
            "buildings": 0.50,
        }


def test_shared_resnet_classifier_dictionary_is_ordered_by_class_names():
    images = [np.zeros((32, 48, 3), dtype=np.uint8)]
    env = RegionSelectionEnv(images, DictClassifier())
    _, info = env.reset(seed=42)
    assert info["classifier_probabilities"].tolist() == pytest.approx(
        [0.5, 0.2, 0.1, 0.1, 0.05, 0.05]
    )


def test_dictionary_classifier_rejects_mismatched_class_names():
    class InvalidDictClassifier:
        class_names = ["buildings", "forest", "glacier", "mountain", "sea", "unknown"]

        def predict(self, image_rgb):
            return {name: 1 / 6 for name in DictClassifier.class_names}

    env = RegionSelectionEnv(
        [np.zeros((32, 48, 3), dtype=np.uint8)], InvalidDictClassifier()
    )
    with pytest.raises(ValueError, match="class_names must match"):
        env.reset(seed=42)


def test_manifest_factory_uses_r2_manifest_and_class_order(tmp_path):
    import csv
    from PIL import Image
    from src.environment import create_env_from_manifest

    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")

    class R2ContractClassifier(FixedClassifier):
        class_names = list(names)

    rows = []
    for index, name in enumerate(names):
        image_path = tmp_path / f"{name}.png"
        Image.fromarray(np.full((16, 20, 3), index, dtype=np.uint8)).save(image_path)
        rows.append({
            "filepath": image_path.name,
            "label": name,
            "split": "train",
            "source": "seg_train",
            "sha256": f"{index:064x}",
        })
        rows.append({
            "filepath": image_path.name,
            "label": name,
            "split": "validation",
            "source": "seg_train",
            "sha256": f"{index:064x}",
        })
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["filepath", "label", "split", "source", "sha256"]
        )
        writer.writeheader()
        writer.writerows(rows)

    train_env = create_env_from_manifest(
        tmp_path, manifest, classifier=R2ContractClassifier(), split="train"
    )
    assert train_env.reward_mode == "label"
    assert train_env.labels.tolist() == list(range(6))

    validation_env = create_env_from_manifest(
        tmp_path, manifest, classifier=R2ContractClassifier(), split="validation"
    )
    assert validation_env.reward_mode == "confidence"
    assert validation_env.labels is None
    _, info = validation_env.reset(seed=42)
    assert "label" not in info and "labels" not in info


def test_manifest_factory_rejects_label_reward_on_validation(tmp_path):
    import csv
    from src.environment import create_env_from_manifest

    manifest = tmp_path / "manifest.csv"
    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath", "label", "split"])
        writer.writeheader()
        for name in names:
            writer.writerow({"filepath": "unused.png", "label": name, "split": "validation"})
    with pytest.raises(ValueError, match="must not use label-based"):
        create_env_from_manifest(
            tmp_path, manifest, classifier=FixedClassifier(),
            split="validation", reward_mode="label"
        )


def test_manifest_factory_keeps_dataset_lazy_until_reset(tmp_path):
    import csv
    from PIL import Image
    from src.environment import ImagePathDataset, create_env_from_manifest

    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")
    rows = []
    for index, name in enumerate(names):
        image_path = tmp_path / f"{name}.png"
        Image.fromarray(np.full((12, 14, 3), index, dtype=np.uint8)).save(image_path)
        rows.append({"filepath": image_path.name, "label": name, "split": "validation"})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    env = create_env_from_manifest(
        tmp_path, manifest, classifier=FixedClassifier(), split="validation"
    )
    assert isinstance(env.images, ImagePathDataset)
    assert env._current_image is None
    observation, _ = env.reset(seed=42)
    assert env._current_image.shape == (12, 14, 3)
    assert observation.shape == (224, 224, 3)



class BrightRegionClassifier:
    """Confidence increases with the proportion of bright pixels in the crop."""

    def predict(self, image_rgb):
        score = float(image_rgb.mean() / 255.0)
        return np.asarray([score, 1.0 - score, 0, 0, 0, 0], dtype=np.float32)


def test_stop_returns_the_best_region_visited_not_the_last_one():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:, 50:] = 255
    env = RegionSelectionEnv(
        [image], BrightRegionClassifier(), initial_window_ratio=0.75,
        move_fraction=0.20, reward_mode="confidence",
    )
    env.reset(seed=7)
    env.step(int(Action.RIGHT))
    _, _, terminated, truncated, info = env.step(int(Action.LEFT))
    assert not terminated and not truncated
    best_window = info["best_window_xyxy"]

    _, _, terminated, truncated, info = env.step(int(Action.STOP))
    assert terminated and not truncated
    assert info["window_xyxy"] == best_window
    assert info["stop_reason"] == "agent_stop"
    assert info["best_score"] == pytest.approx(2 / 3, abs=0.03)


def test_patience_stops_after_consecutive_steps_without_best_score():
    env = make_env(no_improvement_patience=2)
    env.reset(seed=1, options={"image_index": 0})
    _, _, terminated, truncated, _ = env.step(int(Action.LEFT))
    assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step(int(Action.UP))
    assert terminated and not truncated
    assert info["stop_reason"] == "no_improvement"
    assert info["no_improvement_steps"] == 2
    assert info["window_xyxy"] == info["best_window_xyxy"]


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_no_improvement_patience_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="positive integer"):
        make_env(no_improvement_patience=value)



@pytest.mark.parametrize("unsafe_path", ["../outside.png", "/tmp/outside.png"])
def test_manifest_factory_rejects_paths_outside_dataset_root(tmp_path, unsafe_path):
    import csv
    from src.environment import create_env_from_manifest

    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath", "label", "split"])
        writer.writeheader()
        for index, name in enumerate(names):
            writer.writerow({
                "filepath": unsafe_path if index == 0 else f"{name}.png",
                "label": name,
                "split": "validation",
            })

    with pytest.raises(ValueError, match="safe relative path"):
        create_env_from_manifest(
            tmp_path, manifest, classifier=FixedClassifier(), split="validation"
        )


def test_manifest_factory_rejects_duplicate_image_paths(tmp_path):
    import csv
    from PIL import Image
    from src.environment import create_env_from_manifest

    image_path = tmp_path / "same.png"
    Image.fromarray(np.zeros((12, 14, 3), dtype=np.uint8)).save(image_path)
    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath", "label", "split"])
        writer.writeheader()
        for name in names:
            writer.writerow({"filepath": "same.png", "label": name, "split": "validation"})

    with pytest.raises(ValueError, match="duplicate filepath"):
        create_env_from_manifest(
            tmp_path, manifest, classifier=FixedClassifier(), split="validation"
        )


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_observation_size_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="observation_size must be a positive integer"):
        make_env(observation_size=value)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_max_steps_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="max_steps must be a positive integer"):
        make_env(max_steps=value)


@pytest.mark.parametrize("image_index", [True, 1.5, "1"])
def test_reset_rejects_non_integer_image_index(image_index):
    env = make_env()
    with pytest.raises(ValueError, match="image_index must be an integer"):
        env.reset(seed=0, options={"image_index": image_index})


@pytest.mark.parametrize("pixel", [float("nan"), float("inf"), -float("inf")])
def test_rgb_rejects_non_finite_float_pixels(pixel):
    env = RegionSelectionEnv(
        [np.zeros((16, 16, 3), dtype=np.float32)],
        FixedClassifier(),
    )
    image = np.zeros((16, 16, 3), dtype=np.float32)
    image[0, 0, 0] = pixel
    env.images = [image]
    with pytest.raises(ValueError, match="only finite values"):
        env.reset(seed=0)


def test_consecutive_no_improvement_patience_resets_when_score_recovers():
    env = make_env(no_improvement_patience=2, no_improvement_mode="consecutive")
    scores = iter([0.45, 0.50, 0.60, 0.55, 0.58])
    def predict_with_scores(observation):
        value = next(scores)
        return np.asarray([value, 1.0 - value, 0, 0, 0, 0], dtype=np.float32)

    env._predict = predict_with_scores
    env.reset(seed=1, options={"image_index": 0})

    _, _, terminated, truncated, info = env.step(int(Action.LEFT))
    assert not terminated and not truncated
    assert info["no_improvement_steps"] == 0
    _, _, terminated, truncated, info = env.step(int(Action.RIGHT))
    assert not terminated and not truncated
    assert info["no_improvement_steps"] == 1
    _, _, terminated, truncated, info = env.step(int(Action.UP))
    assert not terminated and not truncated
    assert info["no_improvement_steps"] == 0


def test_since_best_patience_does_not_reset_on_sub_best_recovery():
    env = make_env(no_improvement_patience=2, no_improvement_mode="since_best")
    scores = iter([0.45, 0.50, 0.60, 0.55, 0.58])

    def predict_with_scores(observation):
        value = next(scores)
        return np.asarray([value, 1.0 - value, 0, 0, 0, 0], dtype=np.float32)

    env._predict = predict_with_scores
    env.reset(seed=1, options={"image_index": 0})
    env.step(int(Action.LEFT))
    env.step(int(Action.RIGHT))
    _, _, terminated, truncated, info = env.step(int(Action.UP))
    assert terminated and not truncated
    assert info["stop_reason"] == "no_improvement"
    assert info["no_improvement_steps"] == 2
    assert info["best_score"] == pytest.approx(0.60)


@pytest.mark.parametrize("mode", ["unknown", "", None])
def test_no_improvement_mode_rejects_unknown_values(mode):
    with pytest.raises(ValueError, match="no_improvement_mode"):
        make_env(no_improvement_mode=mode)


def test_initial_window_ratio_one_starts_from_the_full_image():
    image = np.arange(60 * 100 * 3, dtype=np.uint8).reshape(60, 100, 3)
    env = RegionSelectionEnv(
        [image], FixedClassifier(), initial_window_ratio=1.0
    )
    observation, info = env.reset(seed=42)
    assert info["window_xyxy"] == (0, 0, 100, 60)
    assert info["best_window_xyxy"] == (0, 0, 100, 60)
    assert observation.shape == (224, 224, 3)
    assert observation.dtype == np.uint8


class MeanClassifier:
    def predict(self, image_rgb):
        score = float(image_rgb.mean() / 255.0)
        return np.asarray([0.5 + 0.5 * score, 0.5 - 0.5 * score, 0, 0, 0, 0], dtype=np.float32)


def test_immediate_stop_is_not_rewarded_when_crop_underperforms_full_image():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    image[20:80, 20:80] = 0
    env = RegionSelectionEnv(
        [image], MeanClassifier(), initial_window_ratio=0.6,
        reward_mode="confidence", terminal_bonus=0.2, step_cost=0.01,
    )
    env.reset(seed=42)
    _, reward, terminated, truncated, info = env.step(int(Action.STOP))
    assert terminated and not truncated
    assert info["baseline_score"] > info["best_score"]
    assert reward == pytest.approx(-0.01)


def test_terminal_bonus_requires_improvement_over_full_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:, 50:] = 255
    env = RegionSelectionEnv(
        [image], BrightRegionClassifier(), initial_window_ratio=0.75,
        reward_mode="confidence", terminal_bonus=0.2, step_cost=0.01,
    )
    env.reset(seed=7)
    _, _, terminated, truncated, _ = env.step(int(Action.RIGHT))
    assert not terminated and not truncated
    _, reward, terminated, truncated, info = env.step(int(Action.STOP))
    assert terminated and not truncated
    assert info["best_score"] > info["baseline_score"]
    assert reward > -0.01


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (Action.UP, (12, 0, 87, 60)),
        (Action.DOWN, (12, 20, 87, 80)),
        (Action.LEFT, (0, 10, 75, 70)),
        (Action.RIGHT, (25, 10, 100, 70)),
        (Action.SHRINK, (12, 10, 87, 70)),
    ],
)
def test_full_frame_v2_first_action_selects_a_directional_region(action, expected):
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    env = RegionSelectionEnv(
        [image], FixedClassifier(), initial_window_ratio=1.0,
        enforce_action_mask=True,
    )
    env.reset(seed=42)
    assert env.action_mask().tolist() == [True, True, True, True, True, False]
    _, _, terminated, truncated, info = env.step(int(action))
    assert not terminated and not truncated
    assert info["window_xyxy"] == expected


def test_v2_stop_is_masked_on_first_step_even_when_enforced():
    env = make_env(initial_window_ratio=1.0, enforce_action_mask=True)
    env.reset(seed=42)
    with pytest.raises(ValueError, match="Invalid action"):
        env.step(int(Action.STOP))

@pytest.mark.parametrize("ratio", [0.75, 1.0])
def test_manifest_factory_forwards_initial_window_ratio(tmp_path, ratio):
    import csv
    from PIL import Image
    from src.environment import create_env_from_manifest

    names = ("buildings", "forest", "glacier", "mountain", "sea", "street")
    rows = []
    for index, name in enumerate(names):
        image_path = tmp_path / f"{name}.png"
        Image.fromarray(np.full((100, 200, 3), index, dtype=np.uint8)).save(image_path)
        rows.append({"filepath": image_path.name, "label": name, "split": "validation"})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filepath", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    env = create_env_from_manifest(
        tmp_path, manifest, classifier=FixedClassifier(),
        split="validation", initial_window_ratio=ratio,
    )
    try:
        _, info = env.reset(seed=42, options={"image_index": 0})
        x0, y0, x1, y1 = info["window_xyxy"]
        assert x1 - x0 == round(200 * ratio)
        assert y1 - y0 == round(100 * ratio)
    finally:
        env.close()


def test_lazy_image_dataset_supports_slices(tmp_path):
    from PIL import Image
    from src.environment import ImagePathDataset

    paths = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        Image.fromarray(np.full((5, 7, 3), index, dtype=np.uint8)).save(path)
        paths.append(path)

    dataset = ImagePathDataset(paths)
    images = dataset[1:]
    assert len(images) == 2
    assert [int(image[0, 0, 0]) for image in images] == [1, 2]
    assert dataset[:1][0].shape == (5, 7, 3)
