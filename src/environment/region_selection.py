"""Gymnasium environment for sequential image-region selection."""
from enum import IntEnum
import math
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from PIL import Image
from gymnasium import spaces


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    SHRINK = 4
    STOP = 5


class RegionSelectionEnv(gym.Env[np.ndarray, int]):
    """Move/shrink a window; labels are private and training-reward only."""

    metadata = {"render_modes": []}
    ACTION_NAMES = ("up", "down", "left", "right", "shrink", "stop")

    def __init__(
        self,
        images: Sequence[np.ndarray],
        classifier: Any,
        labels: Sequence[int] | None = None,
        *,
        observation_size: int = 224,
        initial_window_ratio: float = 0.75,
        initial_zoom_ratio: float = 0.75,
        min_window_ratio: float = 0.25,
        move_fraction: float = 0.20,
        max_steps: int = 10,
        step_cost: float = 0.01,
        terminal_bonus: float = 0.10,
        reward_mode: str = "confidence",
        no_improvement_patience: int | None = None,
        no_improvement_mode: str = "since_best",
        relative_reward: bool = False,
        enforce_action_mask: bool = False,
    ) -> None:
        super().__init__()
        if len(images) == 0:
            raise ValueError("images must contain at least one image")
        if (
            isinstance(observation_size, bool)
            or not isinstance(observation_size, int)
            or observation_size <= 0
        ):
            raise ValueError("observation_size must be a positive integer")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if not 0 < min_window_ratio <= initial_window_ratio <= 1:
            raise ValueError("require 0 < min_window_ratio <= initial_window_ratio <= 1")
        if not math.isfinite(initial_zoom_ratio) or not 0 < initial_zoom_ratio < 1:
            raise ValueError("initial_zoom_ratio must be finite and in (0, 1)")
        if not 0 < move_fraction <= 1:
            raise ValueError("move_fraction must be in (0, 1]")
        if not math.isfinite(initial_window_ratio) or not math.isfinite(min_window_ratio):
            raise ValueError("window ratios must be finite")
        if not math.isfinite(move_fraction):
            raise ValueError("move_fraction must be finite")
        if not math.isfinite(step_cost) or step_cost < 0:
            raise ValueError("step_cost must be finite and non-negative")
        if not math.isfinite(terminal_bonus) or terminal_bonus < 0:
            raise ValueError("terminal_bonus must be finite and non-negative")
        if no_improvement_patience is not None and (
            isinstance(no_improvement_patience, bool)
            or not isinstance(no_improvement_patience, int)
            or no_improvement_patience <= 0
        ):
            raise ValueError("no_improvement_patience must be a positive integer or None")
        if no_improvement_mode not in {"consecutive", "since_best"}:
            raise ValueError("no_improvement_mode must be 'consecutive' or 'since_best'")
        if reward_mode not in {"label", "confidence"}:
            raise ValueError("reward_mode must be 'label' or 'confidence'")
        if reward_mode == "confidence" and labels is not None:
            raise ValueError("labels must not be supplied for validation/test reward")
        if reward_mode == "label" and labels is None:
            raise ValueError("labels are required for label-based training reward")
        if labels is not None and len(labels) != len(images):
            raise ValueError("images and labels must have the same length")

        # Keep image sources lazy: large image datasets should not be copied
        # entirely into RAM. Only the image selected by reset() is decoded.
        self.images = images
        self._current_image = None
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        if self.labels is not None and np.any((self.labels < 0) | (self.labels >= 6)):
            raise ValueError("labels must be class indices in [0, 5]")
        self.classifier = classifier
        self.observation_size = observation_size
        self.initial_window_ratio = initial_window_ratio
        self.initial_zoom_ratio = initial_zoom_ratio
        self.min_window_ratio = min_window_ratio
        self.move_fraction = move_fraction
        self.max_steps = max_steps
        self.step_cost = step_cost
        self.terminal_bonus = terminal_bonus
        self.reward_mode = reward_mode
        self.relative_reward = relative_reward
        self.enforce_action_mask = enforce_action_mask
        if relative_reward and initial_window_ratio != 1.0:
            raise ValueError("Relative v2 protocol requires full-frame initialization")
        self.no_improvement_patience = no_improvement_patience
        self.no_improvement_mode = no_improvement_mode
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(
            0, 255, (observation_size, observation_size, 3), dtype=np.uint8
        )
        self._episode_done = True

    @staticmethod
    def _rgb(image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4) or min(arr.shape[:2]) < 1:
            raise ValueError("images must have shape (H, W, 3) or (H, W, 4)")
        arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                if not np.all(np.isfinite(arr)):
                    raise ValueError("floating-point images must contain only finite values")
                if arr.size and arr.max() <= 1:
                    arr = arr * 255
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    def _crop(self) -> np.ndarray:
        x0, y0, x1, y1 = self._window
        crop = self._current_image[y0:y1, x0:x1]
        return np.asarray(
            Image.fromarray(crop).resize(
                (self.observation_size, self.observation_size), Image.Resampling.BILINEAR
            ), dtype=np.uint8
        ).copy()

    def _predict(self, observation: np.ndarray) -> np.ndarray:
        predict = getattr(self.classifier, "predict", self.classifier)
        prediction = predict(observation)
        if isinstance(prediction, dict):
            # SceneClassifier (R2) exposes {class_name: probability}; its
            # checkpoint stores the canonical alphabetical class order.
            class_names = getattr(self.classifier, "class_names", None)
            if class_names is None:
                class_names = sorted(prediction)
            if len(class_names) != 6 or set(class_names) != set(prediction):
                raise ValueError(
                    "classifier class_names must match the six probability keys"
                )
            probs = np.asarray([prediction[name] for name in class_names], dtype=np.float32)
        else:
            probs = np.asarray(prediction, dtype=np.float32).squeeze()
        if probs.shape != (6,):
            raise ValueError("classifier.predict must return six class probabilities")
        if not np.all(np.isfinite(probs)) or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError("classifier probabilities must be finite, non-negative and non-zero")
        return probs / probs.sum()

    def _score(self, probs: np.ndarray) -> float:
        if self.reward_mode == "label":
            return float(probs[int(self.labels[self._image_index])])
        return float(probs.max())

    def _full_image_observation(self) -> np.ndarray:
        return np.asarray(
            Image.fromarray(self._current_image).resize(
                (self.observation_size, self.observation_size), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        ).copy()

    def _info(self, action: int | None = None) -> dict[str, Any]:
        x0, y0, x1, y1 = self._window
        h, w = self._current_image.shape[:2]
        info = {
            "window_xyxy": self._window,
            "window_normalized": (x0 / w, y0 / h, x1 / w, y1 / h),
            "step": self._steps,
            "classifier_probabilities": self._last_probs.copy(),
            "best_window_xyxy": self._best_window,
            "best_score": self._best_score,
            "baseline_score": self._baseline_score,
            "no_improvement_steps": self._no_improvement_steps,
            "stop_reason": self._stop_reason,
            "trajectory": [dict(item) for item in self._trajectory],
        }
        if action is not None:
            info.update(action=int(action), action_name=self.ACTION_NAMES[int(action)])
        return info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        index = options.get("image_index")
        if index is not None and (
            isinstance(index, bool) or not isinstance(index, (int, np.integer))
        ):
            raise ValueError("image_index must be an integer")
        self._image_index = (
            int(self.np_random.integers(len(self.images))) if index is None else int(index)
        )
        if not 0 <= self._image_index < len(self.images):
            raise IndexError("image_index is outside the dataset")
        self._current_image = self._rgb(self.images[self._image_index])
        h, w = self._current_image.shape[:2]
        ww = max(1, round(w * self.initial_window_ratio))
        wh = max(1, round(h * self.initial_window_ratio))
        x0, y0 = (w - ww) // 2, (h - wh) // 2
        self._window = (x0, y0, x0 + ww, y0 + wh)
        self._steps, self._trajectory, self._episode_done = 0, [], False
        # Compare candidate regions against the same image's full-frame score.
        # This prevents a terminal bonus for an immediate, inferior STOP.
        self._baseline_probs = self._predict(self._full_image_observation())
        self._baseline_score = self._score(self._baseline_probs)
        obs = self._crop()
        self._last_probs = self._predict(obs)
        self._previous_score = self._score(self._last_probs)
        self._best_score = float(self._last_probs.max()) if self.relative_reward else self._previous_score
        self._best_window = self._window
        self._best_probs = self._last_probs.copy()
        self._no_improvement_steps = 0
        self._stop_reason = None
        self._trajectory.append({"step": 0, "action": "reset", "window_xyxy": self._window})
        return obs, self._info()

    def action_mask(self) -> np.ndarray:
        """Geometry-only mask. First STOP is blocked if a real move is possible."""
        if self._episode_done:
            raise RuntimeError("Reset before querying actions")
        old = self._window
        valid = np.ones(6, dtype=bool)
        for action in list(Action)[:5]:
            self._move(action)
            valid[int(action)] = self._window != old
            self._window = old
        valid[5] = self._steps > 0 or not valid[:5].any()
        return valid

    def _move(self, action: Action) -> None:
        h, w = self._current_image.shape[:2]
        x0, y0, x1, y1 = self._window
        ww, wh = x1 - x0, y1 - y0
        # From a full-frame V2 observation, directional actions must be able
        # to choose an initial region. Previously every translation was clipped
        # to the full-frame boundary, leaving SHRINK as the only valid first
        # action and forcing a centre-crop policy for every image.
        full_frame = x0 == 0 and y0 == 0 and x1 == w and y1 == h
        if self.initial_window_ratio == 1.0 and full_frame:
            ww = max(int(np.ceil(w * self.min_window_ratio)), round(w * self.initial_zoom_ratio))
            wh = max(int(np.ceil(h * self.min_window_ratio)), round(h * self.initial_zoom_ratio))
            if action == Action.UP:
                x0, y0 = (w - ww) // 2, 0
            elif action == Action.DOWN:
                x0, y0 = (w - ww) // 2, h - wh
            elif action == Action.LEFT:
                x0, y0 = 0, (h - wh) // 2
            elif action == Action.RIGHT:
                x0, y0 = w - ww, (h - wh) // 2
            else:  # SHRINK selects the centred initial crop.
                x0, y0 = (w - ww) // 2, (h - wh) // 2
            self._window = (int(x0), int(y0), int(x0 + ww), int(y0 + wh))
            return
        if action == Action.SHRINK:
            nw = max(int(np.ceil(w * self.min_window_ratio)), round(ww * 0.8))
            nh = max(int(np.ceil(h * self.min_window_ratio)), round(wh * 0.8))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            x0, y0, ww, wh = cx - nw // 2, cy - nh // 2, nw, nh
        else:
            dx = max(1, round(ww * self.move_fraction))
            dy = max(1, round(wh * self.move_fraction))
            if action == Action.UP:
                y0 -= dy
            elif action == Action.DOWN:
                y0 += dy
            elif action == Action.LEFT:
                x0 -= dx
            elif action == Action.RIGHT:
                x0 += dx
        x0 = min(max(0, x0), w - ww)
        y0 = min(max(0, y0), h - wh)
        self._window = (int(x0), int(y0), int(x0 + ww), int(y0 + wh))

    def step(self, action: int):
        if self._episode_done:
            raise RuntimeError("episode is finished; call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError("action must be an integer in [0, 5]")
        action = Action(int(action))
        if self.enforce_action_mask and not self.action_mask()[int(action)]:
            raise ValueError("Invalid action for current geometry")
        self._steps += 1
        previous_score = self._previous_score
        requested_stop = action == Action.STOP
        if not requested_stop:
            self._move(action)

        obs = self._crop()
        self._last_probs = self._predict(obs)
        score = self._score(self._last_probs)
        visited_window = self._window
        reward = score - previous_score - self.step_cost

        rank = float(self._last_probs.max()) if self.relative_reward else score
        improved_best = rank > self._best_score + 1e-12
        improved_previous = score > previous_score + 1e-12
        if improved_best:
            self._best_score = rank
            self._best_window = self._window
            self._best_probs = self._last_probs.copy()

        if not requested_stop:
            improved_reference = (
                improved_previous
                if self.no_improvement_mode == "consecutive"
                else improved_best
            )
            self._no_improvement_steps = (
                0 if improved_reference else self._no_improvement_steps + 1
            )

        patience_stop = (
            not requested_stop
            and self.no_improvement_patience is not None
            and self._no_improvement_steps >= self.no_improvement_patience
        )
        terminated = requested_stop or patience_stop
        truncated = self._steps >= self.max_steps and not terminated

        # The episode always returns the best region found, not merely the last
        # region visited. This is important when confidence fluctuates.
        if terminated or truncated:
            self._window = self._best_window
            self._last_probs = self._best_probs.copy()
            obs = self._crop()
            reward = self._best_score - previous_score - self.step_cost
            if (requested_stop or patience_stop) and (
                self._best_score > self._baseline_score + 1e-12
            ):
                reward += self.terminal_bonus
            if self.relative_reward:
                # The same confidence-only ROI rule is used on train/validation/test.
                # Dense deltas telescope at gamma=1 to selected score - full score.
                # Reward improvement relative to the CNN, not STOP itself.
                reward = self._score(self._best_probs) - previous_score - self.step_cost
                if self.reward_mode == "label":
                    target = int(self.labels[self._image_index])
                    gain = int(self._best_probs.argmax() == target) - int(self._baseline_probs.argmax() == target)
                else:
                    gain = float(self._best_probs.max() - self._baseline_probs.max())
                reward += self.terminal_bonus * gain
            self._stop_reason = (
                "agent_stop" if requested_stop
                else "no_improvement" if patience_stop
                else "max_steps"
            )

        self._previous_score = score
        self._episode_done = terminated or truncated
        self._trajectory.append({
            "step": self._steps,
            "action": self.ACTION_NAMES[int(action)],
            "window_xyxy": visited_window,
            "selected_window_xyxy": self._window,
            "score": float(score),
            "best_score": float(self._best_score),
        })
        return obs, float(reward), bool(terminated), bool(truncated), self._info(int(action))
