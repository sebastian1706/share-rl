#!/usr/bin/env python
"""Train the stock lerobot reward classifier on a rollout LeRobotDataset.

The dataset is expected to be an on-policy rollout dataset as written by
``share/scripts/learner_server.py`` (per-frame ``next.reward`` with 1.0 on the
LED-detected success frame). Episodes are split train/test at the episode
level (stratified by success). The last ``--positive-tail`` frames of every
successful episode are relabeled as positive, and class imbalance is handled
with a WeightedRandomSampler.

``--extra-roots`` adds more datasets labeled the same way as ``--dataset-root`` (e.g. rollouts
whose success labels were checked). ``--negative-roots`` adds rollout datasets as hard negatives only: every frame of their
episodes without reward, and the frames of rewarded episodes before the last
``--negative-skip-tail`` frames. Their success labels come from the classifier itself,
so none of their frames is used as a positive.

``--seated-force-z`` extends the positives of successful episodes backwards over the frames at
their end where the tool-z force (state entry ``--force-z-index``, default the Fz of a state
that ends with the 6 wrench values) is at or below that value, up to ``--seated-max-tail``
frames. Operators often hold the seated peg for several steps before pressing success; with a
plain ``--positive-tail`` those identical seated frames would be labeled negative. Frames of
episodes without reward that meet the same force condition are left out: their label is
unknown (e.g. a seated peg the old depth gate rejected).

Example:
    python src/share/scripts/train_reward_classifier.py \
        --dataset-root /media/internal/nvme/shared_data/hoermann/insertion/e2e/RightTTL_090726/run/learner-2026-07-09-21-11-33/insert/dataset \
        --output-dir outputs/reward_classifier/RightTTL_090726
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.feature_utils import dataset_to_policy_features
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.sac.reward_model.configuration_classifier import RewardClassifierConfig
from lerobot.policies.sac.reward_model.modeling_classifier import Classifier
from lerobot.utils.constants import OBS_IMAGE, OBS_STATE, REWARD
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging

from share.policies.reward_classifier import StateRewardClassifier, StateRewardClassifierConfig
from share.utils.device import get_safe_torch_device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root of the rollout LeRobotDataset.")
    parser.add_argument("--repo-id", type=str, default="local/reward_classifier", help="Repo id (local load only).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to write checkpoints and metrics.")
    parser.add_argument("--model-name", type=str, default="helper2424/resnet10")
    parser.add_argument(
        "--use-state",
        action="store_true",
        help="Train the state-augmented StateRewardClassifier instead of the stock vision-only classifier.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Images are resized to this square size before the encoder. The stock classifier head "
        "hardcodes a 4x4 feature map, which requires 128x128 inputs for the resnet10 backbone.",
    )
    parser.add_argument("--positive-tail", type=int, default=3, help="Frames at the end of successful episodes labeled positive.")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Fraction of episodes held out for testing.")
    parser.add_argument(
        "--exclude-episodes",
        type=int,
        nargs="*",
        default=[],
        help="Episode indices to leave out entirely, e.g. episodes whose success label is wrong.",
    )
    parser.add_argument(
        "--random-shift",
        type=int,
        default=0,
        help="Training-only augmentation: shift images randomly by up to this many pixels (0 = off).",
    )
    parser.add_argument(
        "--extra-roots",
        type=Path,
        nargs="*",
        default=[],
        help="Extra datasets labeled like --dataset-root (last --positive-tail frames of rewarded episodes "
        "positive); use only rollouts whose rewards were checked.",
    )
    parser.add_argument(
        "--negative-roots",
        type=Path,
        nargs="*",
        default=[],
        help="Extra rollout datasets (same cameras) used only as negatives: all frames of episodes "
        "without reward, and frames of rewarded episodes before their last --negative-skip-tail frames.",
    )
    parser.add_argument(
        "--negative-skip-tail",
        type=int,
        default=5,
        help="Frames at the end of rewarded --negative-roots episodes left out (their label is unknown).",
    )
    parser.add_argument(
        "--seated-force-z",
        type=float,
        default=None,
        help="Also label positive the contiguous frames at the end of successful episodes whose "
        "tool-z force is at or below this value (N, e.g. -10). Off by default.",
    )
    parser.add_argument(
        "--force-z-index",
        type=int,
        default=-4,
        help="State index of the tool-z force for --seated-force-z (-4: state ends with Fx Fy Fz Mx My Mz).",
    )
    parser.add_argument("--seated-max-tail", type=int, default=20, help="Cap on the frames --seated-force-z adds.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-freq", type=int, default=500)
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args(argv)


def compute_relabeled_labels(
    dataset: LeRobotDataset,
    positive_tail: int,
    seated_force_z: float | None = None,
    force_z_index: int = -4,
    seated_max_tail: int = 20,
) -> tuple[np.ndarray, dict[int, list[int]], set[int]]:
    """Return per-frame labels with the last `positive_tail` frames of successful episodes set to 1.

    With ``seated_force_z`` the positives also cover the contiguous end frames whose state
    entry ``force_z_index`` is at or below it (at most ``seated_max_tail`` frames).
    Also returns the frame indices of each episode (in dataset order) and the set of
    successful episode indices.
    """
    columns = ["episode_index", REWARD] + ([OBS_STATE] if seated_force_z is not None else [])
    table = dataset.hf_dataset.select_columns(columns).with_format("numpy")
    episode_indices = np.asarray(table["episode_index"]).reshape(-1)
    rewards = np.asarray(table[REWARD]).reshape(-1)
    force_z = np.stack(table[OBS_STATE])[:, force_z_index] if seated_force_z is not None else None

    labels = np.zeros(len(rewards), dtype=np.float32)
    episode_frames: dict[int, list[int]] = {}
    for idx, episode_index in enumerate(episode_indices):
        episode_frames.setdefault(int(episode_index), []).append(idx)

    successful_episodes: set[int] = set()
    for episode_index, frames in episode_frames.items():
        if rewards[frames[-1]] > 0:
            successful_episodes.add(episode_index)
            labels[frames[-positive_tail:]] = 1.0
            if force_z is not None:
                for idx in reversed(frames[-seated_max_tail:]):
                    if force_z[idx] > seated_force_z:
                        break
                    labels[idx] = 1.0

    return labels, episode_frames, successful_episodes


def split_episodes(
    episode_frames: dict[int, list[int]],
    successful_episodes: set[int],
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Episode-level train/test split, stratified by episode success."""
    rng = np.random.default_rng(seed)
    train_frames: list[int] = []
    test_frames: list[int] = []
    for group in (sorted(successful_episodes), sorted(set(episode_frames) - successful_episodes)):
        group = list(group)
        rng.shuffle(group)
        num_test = max(1, round(len(group) * test_ratio)) if group else 0
        for episode_index in group[:num_test]:
            test_frames.extend(episode_frames[episode_index])
        for episode_index in group[num_test:]:
            train_frames.extend(episode_frames[episode_index])
    return train_frames, test_frames


class RelabeledSubset(Dataset):
    """Subset of a LeRobotDataset with `next.reward` replaced by relabeled classifier targets."""

    def __init__(self, dataset: LeRobotDataset, indices: list[int], labels: np.ndarray, keep_state: bool = True):
        self.dataset = dataset
        self.indices = indices
        self.labels = labels
        # Image-only classifiers drop the state, so datasets with different state layouts mix.
        self.keep_state = keep_state

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        idx = self.indices[i]
        item = self.dataset[idx]
        # Only the model inputs and the label, so subsets of different datasets can be batched.
        item = {
            key: value
            for key, value in item.items()
            if key.startswith(OBS_IMAGE) or (self.keep_state and key == OBS_STATE)
        }
        item[REWARD] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item

    def subset_labels(self) -> np.ndarray:
        return self.labels[self.indices]


def drop_seated_failures(
    dataset: LeRobotDataset,
    episode_frames: dict[int, list[int]],
    successful_episodes: set[int],
    seated_force_z: float | None = None,
    force_z_index: int = -4,
    seated_max_tail: int = 20,
) -> dict[int, list[int]]:
    """Remove frames of episodes without reward whose tool-z force says "seated" (label unknown)."""
    if seated_force_z is None:
        return episode_frames
    force_z = np.stack(dataset.hf_dataset.select_columns([OBS_STATE]).with_format("numpy")[OBS_STATE])[:, force_z_index]
    kept = {}
    for episode_index, frames in episode_frames.items():
        if episode_index not in successful_episodes:
            frames = [idx for idx in frames if force_z[idx] > seated_force_z]
        if frames:
            kept[episode_index] = frames
    return kept


def negative_frames(dataset: LeRobotDataset, skip_tail: int, **seated_kwargs) -> dict[int, list[int]]:
    """Frames of a rollout dataset that are safe negatives, grouped by episode.

    All frames of episodes without reward, and the frames of rewarded episodes before their
    last ``skip_tail`` frames and outside their seated end (``seated_kwargs`` as in
    ``compute_relabeled_labels``).
    """
    seated, episode_frames, rewarded_episodes = compute_relabeled_labels(dataset, positive_tail=1, **seated_kwargs)
    episode_frames = drop_seated_failures(dataset, episode_frames, rewarded_episodes, **seated_kwargs)
    table = dataset.hf_dataset.select_columns([REWARD]).with_format("numpy")
    rewards = np.asarray(table[REWARD]).reshape(-1)
    negatives: dict[int, list[int]] = {}
    for episode_index, frames in episode_frames.items():
        rewarded = episode_index in rewarded_episodes or rewards[frames].sum() > 0
        keep = [idx for idx in frames[: max(len(frames) - skip_tail, 0)] if not seated[idx]] if rewarded else frames
        if keep:
            negatives[episode_index] = keep
    return negatives


def make_train_loader(
    subset: RelabeledSubset | list[RelabeledSubset], batch_size: int, num_workers: int, seed: int
) -> DataLoader:
    subsets = subset if isinstance(subset, list) else [subset]
    subset = ConcatDataset(subsets) if len(subsets) > 1 else subsets[0]
    subset_labels = np.concatenate([part.subset_labels() for part in subsets])
    num_pos = int(subset_labels.sum())
    num_neg = len(subset_labels) - num_pos
    if num_pos == 0 or num_neg == 0:
        raise ValueError(f"Train split needs both classes, got {num_pos} positive / {num_neg} negative frames.")
    weights = np.where(subset_labels > 0, 1.0 / num_pos, 1.0 / num_neg)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(subset),
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        subset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def predict_probs(policy, batch: dict, image_keys: list[str]) -> torch.Tensor:
    images = [batch[key] for key in image_keys]
    if isinstance(policy, StateRewardClassifier):
        return policy.predict(images, state=batch[OBS_STATE]).probabilities
    return policy.predict(images).probabilities


def resize_images(batch: dict, image_keys: list[str], image_size: int) -> dict:
    for key in image_keys:
        if batch[key].shape[-1] != image_size or batch[key].shape[-2] != image_size:
            batch[key] = torch.nn.functional.interpolate(
                batch[key], size=(image_size, image_size), mode="bilinear", align_corners=False
            )
    return batch


def random_shift(batch: dict, image_keys: list[str], pad: int) -> dict:
    """DrQ-style augmentation: replicate-pad each image by `pad` px and crop back at a random offset."""
    if pad <= 0:
        return batch
    for key in image_keys:
        images = batch[key]
        n, _, h, w = images.shape
        padded = torch.nn.functional.pad(images, (pad, pad, pad, pad), mode="replicate")
        offsets = torch.randint(0, 2 * pad + 1, (n, 2), device=images.device)
        batch[key] = torch.stack(
            [padded[i, :, dy : dy + h, dx : dx + w] for i, (dy, dx) in enumerate(offsets.tolist())]
        )
    return batch


@torch.no_grad()
def evaluate(policy, preprocessor, loader: DataLoader, image_keys: list[str], image_size: int) -> dict:
    policy.eval()
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch in loader:
        labels = batch[REWARD].float()
        batch = preprocessor(batch)
        batch = resize_images(batch, image_keys, image_size)
        probs = predict_probs(policy, batch, image_keys)
        all_probs.append(probs.cpu())
        all_labels.append(labels.reshape(-1).cpu())
    policy.train()

    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)

    metrics = {"num_frames": int(labels.numel()), "num_positive": int(labels.sum().item())}
    for threshold in (0.3, 0.5, 0.7, 0.9):
        predictions = (probs > threshold).float()
        tp = int(((predictions == 1) & (labels == 1)).sum())
        fp = int(((predictions == 1) & (labels == 0)).sum())
        fn = int(((predictions == 0) & (labels == 1)).sum())
        tn = int(((predictions == 0) & (labels == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[f"threshold_{threshold}"] = {
            "accuracy": (tp + tn) / labels.numel(),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    return metrics


def run_training(args: argparse.Namespace) -> dict:
    """Train one classifier variant; returns the trained artifacts and split for reuse."""
    set_seed(args.seed)
    device = get_safe_torch_device(args.device, log=True)

    dataset = LeRobotDataset(repo_id=args.repo_id, root=str(args.dataset_root))
    seated_kwargs = dict(
        seated_force_z=args.seated_force_z, force_z_index=args.force_z_index, seated_max_tail=args.seated_max_tail
    )
    labels, episode_frames, successful_episodes = compute_relabeled_labels(dataset, args.positive_tail, **seated_kwargs)
    episode_frames = drop_seated_failures(dataset, episode_frames, successful_episodes, **seated_kwargs)
    excluded = set(args.exclude_episodes or [])
    unknown = excluded - set(episode_frames)
    if unknown:
        raise ValueError(f"--exclude-episodes lists episodes not in the dataset: {sorted(unknown)}")
    if excluded:
        episode_frames = {ep: frames for ep, frames in episode_frames.items() if ep not in excluded}
        successful_episodes = successful_episodes - excluded
        logging.info("Excluding episodes %s", sorted(excluded))
    train_frames, test_frames = split_episodes(episode_frames, successful_episodes, args.test_ratio, args.seed)
    logging.info(
        "Dataset: %d episodes (%d successful), %d frames, %d positive after relabeling (tail=%d)",
        len(episode_frames),
        len(successful_episodes),
        len(labels),
        int(labels.sum()),
        args.positive_tail,
    )
    logging.info(
        "Split: %d train frames (%d positive) / %d test frames (%d positive)",
        len(train_frames),
        int(labels[train_frames].sum()),
        len(test_frames),
        int(labels[test_frames].sum()),
    )

    image_features = sorted(key for key in dataset.meta.features if key.startswith(OBS_IMAGE))
    train_subsets = [RelabeledSubset(dataset, train_frames, labels, keep_state=args.use_state)]
    test_subsets = [RelabeledSubset(dataset, test_frames, labels, keep_state=args.use_state)]
    for extra_root in args.extra_roots:
        extra_dataset = LeRobotDataset(repo_id=args.repo_id, root=str(extra_root))
        extra_images = sorted(key for key in extra_dataset.meta.features if key.startswith(OBS_IMAGE))
        if extra_images != image_features:
            raise ValueError(f"{extra_root} has cameras {extra_images}, expected {image_features}.")
        extra_labels, extra_frames, extra_successes = compute_relabeled_labels(
            extra_dataset, args.positive_tail, **seated_kwargs
        )
        extra_frames = drop_seated_failures(extra_dataset, extra_frames, extra_successes, **seated_kwargs)
        extra_train, extra_test = split_episodes(extra_frames, extra_successes, args.test_ratio, args.seed)
        train_subsets.append(RelabeledSubset(extra_dataset, extra_train, extra_labels, keep_state=args.use_state))
        test_subsets.append(RelabeledSubset(extra_dataset, extra_test, extra_labels, keep_state=args.use_state))
        logging.info(
            "Extra %s: %d episodes (%d successful), %d train / %d test frames, %d positive",
            extra_root,
            len(extra_frames),
            len(extra_successes),
            len(extra_train),
            len(extra_test),
            int(extra_labels.sum()),
        )
    for negative_root in args.negative_roots:
        negative_dataset = LeRobotDataset(repo_id=args.repo_id, root=str(negative_root))
        negative_images = sorted(key for key in negative_dataset.meta.features if key.startswith(OBS_IMAGE))
        if negative_images != image_features:
            raise ValueError(f"{negative_root} has cameras {negative_images}, expected {image_features}.")
        negatives = negative_frames(negative_dataset, args.negative_skip_tail, **seated_kwargs)
        negative_train, negative_test = split_episodes(negatives, set(), args.test_ratio, args.seed)
        negative_labels = np.zeros(len(negative_dataset), dtype=np.float32)
        train_subsets.append(RelabeledSubset(negative_dataset, negative_train, negative_labels, keep_state=args.use_state))
        test_subsets.append(RelabeledSubset(negative_dataset, negative_test, negative_labels, keep_state=args.use_state))
        logging.info(
            "Negatives from %s: %d episodes, %d train / %d test frames",
            negative_root,
            len(negatives),
            len(negative_train),
            len(negative_test),
        )

    num_cameras = len(image_features)
    config_cls = StateRewardClassifierConfig if args.use_state else RewardClassifierConfig
    cfg = config_cls(model_name=args.model_name, device=str(device), num_cameras=num_cameras)
    # make_policy() in lerobot 0.5.1 passes dataset_stats/dataset_meta kwargs that
    # Classifier.__init__ does not accept, so fill the features and instantiate directly.
    features = dataset_to_policy_features(dataset.meta.features)
    cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    cfg.input_features = {key: ft for key, ft in features.items() if key not in cfg.output_features}
    cfg.validate_features()
    policy = StateRewardClassifier(cfg) if args.use_state else Classifier(cfg)
    image_keys = [key for key in cfg.input_features if key.startswith(OBS_IMAGE)]
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset.meta.stats)

    train_loader = make_train_loader(train_subsets, args.batch_size, args.num_workers, args.seed)
    test_loader = DataLoader(
        ConcatDataset(test_subsets),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        policy.get_optim_params(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy.train()
    policy.to(device)

    step = 0
    running_loss = 0.0
    running_accuracy = 0.0
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        batch = preprocessor(batch)
        batch = resize_images(batch, image_keys, args.image_size)
        batch = random_shift(batch, image_keys, args.random_shift)
        batch[REWARD] = batch[REWARD].float().reshape(-1).to(device)
        loss, output_dict = policy.forward(batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=cfg.grad_clip_norm)
        optimizer.step()

        step += 1
        running_loss += loss.item()
        running_accuracy += output_dict["accuracy"]
        if step % args.log_freq == 0:
            logging.info(
                "step=%d loss=%.4f accuracy=%.2f%%",
                step,
                running_loss / args.log_freq,
                running_accuracy / args.log_freq,
            )
            running_loss = 0.0
            running_accuracy = 0.0

        if step % args.eval_freq == 0 or step == args.steps:
            metrics = evaluate(policy, preprocessor, test_loader, image_keys, args.image_size)
            summary = metrics["threshold_0.5"]
            logging.info(
                "eval step=%d accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f (threshold=0.5)",
                step,
                summary["accuracy"],
                summary["precision"],
                summary["recall"],
                summary["f1"],
            )
            checkpoint_dir = args.output_dir / "checkpoints" / f"{step:06d}" / "pretrained_model"
            policy.save_pretrained(checkpoint_dir)
            preprocessor.save_pretrained(checkpoint_dir)
            postprocessor.save_pretrained(checkpoint_dir)
            with open(checkpoint_dir / "eval_metrics.json", "w") as f:
                json.dump({"step": step, **metrics}, f, indent=2)

    final_metrics = evaluate(policy, preprocessor, test_loader, image_keys, args.image_size)
    with open(args.output_dir / "final_eval_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    logging.info("Final test metrics: %s", json.dumps(final_metrics, indent=2))

    return {
        "policy": policy,
        "preprocessor": preprocessor,
        "image_keys": image_keys,
        "checkpoint_dir": args.output_dir / "checkpoints" / f"{args.steps:06d}" / "pretrained_model",
        "final_metrics": final_metrics,
        "dataset": dataset,
        "labels": labels,
        "episode_frames": episode_frames,
        "successful_episodes": successful_episodes,
        "test_frames": test_frames,
    }


def main() -> None:
    args = parse_args()
    init_logging()
    run_training(args)


if __name__ == "__main__":
    main()
