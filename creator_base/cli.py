"""Command-line entrypoint for auditing, smoke training, assembly demo, and ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from creator_base.config import Creator2Config
from creator_base.export.onnx_export import (
    export_creator2_onnx_bundle,
    quantize_onnx_bundle_int8,
)
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2TokenStage0AuxHeads
from creator_base.train.stage0b import (
    Stage0BConfig,
    Stage0BContactTrainer,
    Stage0BDataset,
    prepare_stage0b_dataset,
    repartition_stage0b_cache,
)
from creator_base.train.stage1 import (
    Stage1PartBank,
    Stage1SequenceDataset,
    collate_stage1_batch,
    diagnose_stage1_pose,
    evaluate_stage1_loader,
    evaluate_stage1_rollout,
    fit_stage1,
    prepare_stage1_dataset,
    rank_part_ids_by_frequency,
    select_stratified_steps,
)
from creator_base.train.stage2 import (
    Stage2VisionDataset,
    collate_stage2_batch,
    evaluate_stage2_visual_lift,
    fit_stage2,
    prepare_stage2_vision_cache,
    select_stratified_stage2_indices,
    validate_stage2_vision_aux_labels,
)
from creator_base.train.stages import (
    Stage0Mesh2TokenTrainer,
    Stage1MicrostructureTrainer,
    Stage2VisionSFTTrainer,
    StageTrainConfig,
)
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def cmd_audit(config_path: str | None) -> None:
    cfg = Creator2Config.from_yaml(config_path) if config_path else Creator2Config()
    model = Creator2Model(cfg)
    summary = model.parameter_summary()
    print("=== Creator 2 Foundation Parameter Audit ===")
    for name, count in summary.items():
        print(f"  {name:22s}: {count:>12,d} ({count / 1e6:.3f}M)")


def cmd_smoke_stage0(steps: int) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    trainer = Stage0Mesh2TokenTrainer(model.mesh2token, aux)
    for step in range(1, steps + 1):
        batch = trainer.make_synthetic_batch(batch_size=2, seed=step)
        bd = trainer.train_step(batch)
        print(f"[Stage 0A step {step}/{steps}] {json.dumps(bd.terms)}")


def cmd_smoke_stage0b(steps: int) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    trainer = Stage0BContactTrainer(model.mesh2token, aux, Stage0BConfig(device="cpu"))
    for step in range(1, steps + 1):
        batch = trainer.make_synthetic_stage0b_batch(batch_size=2, num_occ_queries=32, seed=step)
        bd = trainer.train_step(batch)
        metrics = trainer.evaluate_batch(batch)
        print(f"[Stage 0B step {step}/{steps}] loss={json.dumps(bd.terms)} metrics={json.dumps(metrics)}")


def cmd_prep_stage0b(args: argparse.Namespace) -> None:
    meta = prepare_stage0b_dataset(
        ldraw_dir=args.ldraw_dir,
        omr_dir=args.omr_dir,
        out_dir=args.out_dir,
        splits_lock_path=args.splits_lock,
        stage0a_split_path=args.stage0a_split,
        num_replay_queries=args.num_replay_queries,
        voxel_resolution=args.voxel_resolution,
        neg_ratio=args.neg_ratio,
        max_pairs_per_set=args.max_pairs_per_set,
        max_sets=args.max_sets,
        unseen_part_val_fraction=args.unseen_part_val_fraction,
        unseen_part_test_fraction=args.unseen_part_test_fraction,
        drop_sets_with_excluded_parts=args.drop_sets_with_excluded_parts,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def _load_tier_loaders(
    data_dir: str | Path,
    split_prefix: str,
    batch_size: int,
    num_replay_queries: int,
    num_workers: int,
) -> dict:
    from torch.utils.data import DataLoader

    root = Path(data_dir)
    loaders = {}
    for tier in ("unseen_sets", "one_unseen", "both_unseen"):
        name = f"{split_prefix}_{tier}"
        if (root / f"pairs_{name}.pt").is_file():
            ds = Stage0BDataset(root, split=name, num_replay_queries=num_replay_queries, augment_views=False)
            if len(ds) > 0:
                loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loaders


def cmd_train_stage0b(args: argparse.Namespace) -> None:
    from torch.utils.data import DataLoader

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    s0b_cfg = Stage0BConfig(
        device=args.device,
        fp16=args.fp16,
        lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale,
        freeze_encoder_epochs=args.freeze_encoder_epochs,
        occ_replay_weight=args.occ_replay_weight,
        udf_replay_weight=args.udf_replay_weight,
        min_geo_retention_iou=args.min_geo_retention_iou,
        port_query_mode=args.port_query_mode,
        port_pos_jitter_mm=args.port_pos_jitter_mm,
        port_normal_jitter_deg=args.port_normal_jitter_deg,
        port_type_weight=args.port_type_weight,
        contact_pos_weight=args.contact_pos_weight,
        contact_distance_scale_mm=args.contact_distance_scale_mm,
        compat_weight=args.compat_weight,
    )
    trainer = Stage0BContactTrainer(model.mesh2token, aux, s0b_cfg)
    if args.init_stage0a:
        rep = trainer.load_stage0a_checkpoint(args.init_stage0a)
        print(f"Loaded Stage 0A checkpoint: {json.dumps(rep)}")

    train_ds = Stage0BDataset(args.data_dir, split="train", num_replay_queries=args.num_replay_queries)
    val_ds = Stage0BDataset(args.data_dir, split="val", num_replay_queries=args.num_replay_queries, augment_views=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.device.startswith("cuda")),
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if len(val_ds) > 0
        else None
    )
    extra_val = _load_tier_loaders(
        args.data_dir, "val", args.batch_size, args.num_replay_queries, args.num_workers
    )
    history = trainer.fit(
        train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        out_dir=args.out_dir,
        extra_val_loaders=extra_val or None,
        geo_retention_cache=args.geo_retention_cache,
    )
    for row in history:
        print(json.dumps(row))


def cmd_eval_stage0b(args: argparse.Namespace) -> None:
    from torch.utils.data import DataLoader

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    s0b_cfg = Stage0BConfig(
        device=args.device,
        port_query_mode=args.port_query_mode,
        contact_distance_scale_mm=args.contact_distance_scale_mm,
    )
    trainer = Stage0BContactTrainer(model.mesh2token, aux, s0b_cfg)
    rep = trainer.load_stage0a_checkpoint(args.ckpt)

    results: dict = {"checkpoint_load": rep}
    val_ds = Stage0BDataset(args.data_dir, split="val", num_replay_queries=args.num_replay_queries, augment_views=False)
    thr = trainer.best_contact_threshold
    if len(val_ds) > 0:
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        val_res = trainer.evaluate_loader(val_loader, prefix="val", tune_threshold=True)
        thr = float(val_res.get("val_cal_threshold", thr))
        results["val"] = val_res
        for name, loader in _load_tier_loaders(
            args.data_dir, "val", args.batch_size, args.num_replay_queries, 0
        ).items():
            results[name] = trainer.evaluate_loader(loader, prefix=name, contact_threshold=thr, tune_threshold=False)

    if args.include_test:
        test_ds = Stage0BDataset(args.data_dir, split="test", num_replay_queries=args.num_replay_queries, augment_views=False)
        if len(test_ds) > 0:
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
            results["test"] = trainer.evaluate_loader(test_loader, prefix="test", contact_threshold=thr, tune_threshold=False)
            for name, loader in _load_tier_loaders(
                args.data_dir, "test", args.batch_size, args.num_replay_queries, 0
            ).items():
                results[name] = trainer.evaluate_loader(loader, prefix=name, contact_threshold=thr, tune_threshold=False)

    if args.geo_retention_cache:
        results["geometry_retention"] = trainer.evaluate_geometry_retention(args.geo_retention_cache)

    parts_path = Path(args.data_dir) / "parts_cache.pt"
    if parts_path.is_file():
        results["epart_retrieval"] = trainer.evaluate_epart_retrieval(parts_path)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


def cmd_repartition_stage0b(args: argparse.Namespace) -> None:
    meta = repartition_stage0b_cache(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        splits_lock_path=args.splits_lock,
        stage0a_split_path=args.stage0a_split,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        unseen_part_val_fraction=args.unseen_part_val_fraction,
        unseen_part_test_fraction=args.unseen_part_test_fraction,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_eval_epart(args: argparse.Namespace) -> None:
    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    trainer = Stage0BContactTrainer(model.mesh2token, aux, Stage0BConfig(device=args.device))
    rep = trainer.load_stage0a_checkpoint(args.ckpt)
    res = {
        "checkpoint_load": rep,
        "epart_retrieval": trainer.evaluate_epart_retrieval(args.parts_cache, max_parts=args.max_parts),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_prep_stage1(args: argparse.Namespace) -> None:
    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    connector = None
    if getattr(args, "connector_dir", None):
        from creator_base.connectors import Pilot

        connector = Pilot(args.connector_dir)
    meta = prepare_stage1_dataset(
        omr_dir=args.omr_dir,
        parts_cache_path=args.parts_cache,
        stage0b_ckpt=args.stage0b_ckpt,
        out_dir=args.out_dir,
        encoder=model.mesh2token,
        splits_lock_path=args.splits_lock,
        stage0b_meta_path=args.stage0b_meta,
        ldraw_dir=getattr(args, "ldraw_dir", None),
        connector=connector,
        allow_unassigned_sets=bool(getattr(args, "allow_unassigned_sets", False)),
        filter_l0_physics=bool(getattr(args, "filter_l0_physics", False)),
        device=args.device,
        max_sets=args.max_sets,
        max_steps_per_set=args.max_steps_per_set,
        max_prior_parts=args.max_prior_parts,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_train_stage1(args: argparse.Namespace) -> None:
    from functools import partial
    from torch.utils.data import DataLoader

    if bool(args.fp16) and bool(args.bf16):
        raise ValueError("Specify at most one of --fp16 or --bf16")

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    s1_cfg = StageTrainConfig(
        device=args.device,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        freeze_mesh2token=args.freeze_mesh2token,
        stochastic_recurrence=bool(getattr(args, "stochastic_recurrence", False)),
        deep_supervision_weight=float(getattr(args, "deep_supervision_weight", 0.0)),
    )
    trainer = Stage1MicrostructureTrainer(model, s1_cfg)
    if args.init_stage0b:
        rep = trainer.load_stage0b_checkpoint(args.init_stage0b)
        print(f"Loaded Stage 0B checkpoint: {json.dumps(rep)}")
    elif args.resume:
        rep = trainer.load_checkpoint(args.resume)
        print(f"Resumed Stage 1 checkpoint: {json.dumps(rep)}")

    shared_bank = Stage1PartBank.load(Path(args.data_dir) / "part_bank.pt")
    train_ds_kwargs: dict[str, object] = {
        "split": "train",
        "part_bank": shared_bank,
        "max_local_parts": args.max_local_parts,
        "hard_neg_prob": args.hard_neg_prob,
    }
    if bool(getattr(args, "yaw_aug", False)):
        train_ds_kwargs["yaw_aug"] = True
    train_ds = Stage1SequenceDataset(args.data_dir, **train_ds_kwargs)
    val_ds = Stage1SequenceDataset(
        args.data_dir,
        split="val",
        part_bank=shared_bank,
        max_local_parts=args.max_local_parts,
        hard_neg_prob=args.hard_neg_prob,
    )
    cache_mib = int(getattr(args, "context_cache_mib", 0))
    if cache_mib < 0 or (cache_mib and args.num_workers != 0):
        raise ValueError("Use nonnegative --context-cache-mib with --num-workers 0 to share cached contexts")
    if cache_mib:
        budget = cache_mib * 1024**2
        train_ds.enable_context_cache(budget * 4 // 5)
        val_ds.enable_context_cache(budget // 5)
    collate_fn = partial(collate_stage1_batch, e_vocab=train_ds.part_bank.e_vocab)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        if len(val_ds) > 0
        else None
    )
    history = fit_stage1(
        trainer,
        train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        num_loops=args.num_loops,
        out_dir=args.out_dir,
    )
    for row in history:
        print(json.dumps(row))


def cmd_eval_stage1_rollout(args: argparse.Namespace) -> None:
    import torch

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    trainer = Stage1MicrostructureTrainer(
        model, StageTrainConfig(device=args.device, freeze_mesh2token=True)
    )
    rep = trainer.load_checkpoint(args.ckpt)
    bank = Stage1PartBank.load(args.part_bank)

    vocab_order_req = str(getattr(args, "vocab_order", "freq"))
    vocab_order_used = "alpha"
    ordered_pids = list(bank.part_ids)
    if vocab_order_req == "freq":
        freq_path_arg = getattr(args, "freq_steps", None)
        freq_path = (
            Path(freq_path_arg)
            if freq_path_arg
            else Path(args.part_bank).parent / "steps_train.pt"
        )
        if freq_path.exists():
            freq_steps = torch.load(freq_path, map_location="cpu", weights_only=False)
            ordered_pids = rank_part_ids_by_frequency(bank, freq_steps)
            vocab_order_used = "freq"

    if args.max_vocab_parts:
        part_ids: list[str] | None = ordered_pids[: int(args.max_vocab_parts)]
    elif vocab_order_used == "freq":
        part_ids = ordered_pids
    else:
        part_ids = None

    connector = None
    if getattr(args, "connector_dir", None):
        from creator_base.connectors import Pilot

        connector = Pilot(args.connector_dir)
    vocab = bank.to_dynamic_vocab(
        model.mesh2token,
        device=args.device,
        part_ids=part_ids,
        ldraw_dir=getattr(args, "ldraw_dir", None),
        connector=connector,
    )

    common_kwargs = dict(
        episode_start=args.episode_start,
        max_model_candidates=args.max_model_candidates,
        trace_steps=args.trace_steps,
        model=model,
        vocab=vocab,
        num_episodes=args.episodes,
        num_steps=args.steps,
        num_loops=args.num_loops,
        top_k_candidates=args.top_k,
        top_f_focus=args.top_f,
        top_p_pairs=args.top_p,
        top_a_angles=int(getattr(args, "top_a", 1)),
        max_consecutive_stalls=args.max_consecutive_stalls,
        occupied_port_penalty=float(getattr(args, "occupied_port_penalty", 8.0)),
        incompatible_pair_penalty=float(getattr(args, "incompatible_pair_penalty", 12.0)),
        adaptive_search=bool(getattr(args, "adaptive_search", True)),
        adaptive_max_focus=int(getattr(args, "adaptive_max_f", 6)),
        adaptive_max_vocab=int(getattr(args, "adaptive_max_k", 8)),
        adaptive_max_pairs=int(getattr(args, "adaptive_max_p", 16)),
        adaptive_max_angles=int(getattr(args, "adaptive_max_a", 4)),
        vocab_repeat_penalty=float(getattr(args, "vocab_repeat_penalty", 0.0)),
        vocab_repeat_window=int(getattr(args, "vocab_repeat_window", 8)),
        vocab_temperature=float(getattr(args, "vocab_temperature", 0.0)),
        buildable_seeds_only=bool(getattr(args, "buildable_seeds_only", False)),
        seed=int(getattr(args, "seed", 42)),
        require_compatible_contact=bool(getattr(args, "require_compatible_contact", True)),
        enable_compliance_settling=bool(getattr(args, "compliance_settling", True)),
        settling_max_angle_deg=float(getattr(args, "settling_max_angle_deg", 5.0)),
        device=args.device,
    )

    strict = evaluate_stage1_rollout(
        **common_kwargs,
        allow_fallback=False,
        export_dir=Path(args.export_dir) / "strict" if args.export_dir else None,
    )
    assisted = None if getattr(args, "strict_only", False) else evaluate_stage1_rollout(
        **common_kwargs,
        allow_fallback=True,
        export_dir=Path(args.export_dir) / "assisted" if args.export_dir else None,
    )
    out = {
        "checkpoint_load": rep,
        "vocab_order_used": vocab_order_used,
        "vocab_size": len(vocab),
        "strict_model_only": strict,
        "engine_assisted": assisted,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_diagnose_stage1_pose(args: argparse.Namespace) -> None:
    import torch

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    trainer = Stage1MicrostructureTrainer(
        model, StageTrainConfig(device=args.device, freeze_mesh2token=True)
    )
    rep = trainer.load_checkpoint(args.ckpt)
    data_dir = Path(args.data_dir)
    bank = Stage1PartBank.load(data_dir / "part_bank.pt")
    steps = torch.load(data_dir / f"steps_{args.split}.pt", map_location="cpu", weights_only=False)
    stratified = bool(getattr(args, "stratified", True))
    steps_per_set = getattr(args, "steps_per_set", None)
    seed = int(getattr(args, "seed", 42))
    step_limit = None if (args.max_steps is None or int(args.max_steps) <= 0) else int(args.max_steps)
    target_slice = (
        select_stratified_steps(steps, max_steps=step_limit, steps_per_set=steps_per_set, seed=seed)
        if stratified
        else (steps[:step_limit] if step_limit is not None else steps)
    )
    # Restrict vocab to parts actually referenced by the diagnostic slice for fast mesh loading
    used_pids: list[str] = []
    seen: set[str] = set()
    for rec in target_slice:
        for v in list(rec["prior_vocab_idx"]) + [int(rec["child_vocab_idx"])]:
            pid = bank.part_ids[int(v)]
            if pid not in seen:
                seen.add(pid)
                used_pids.append(pid)
    connector = None
    if getattr(args, "connector_dir", None):
        from creator_base.connectors import Pilot

        connector = Pilot(args.connector_dir)
    vocab = bank.to_dynamic_vocab(
        model.mesh2token,
        device=args.device,
        part_ids=used_pids if used_pids else None,
        ldraw_dir=getattr(args, "ldraw_dir", None),
        connector=connector,
    )
    diag = diagnose_stage1_pose(
        model=model,
        vocab=vocab,
        steps=steps,
        part_bank=bank,
        omr_dir=getattr(args, "omr_dir", None),
        max_steps=args.max_steps,
        num_loops=args.num_loops,
        top_f_focus=args.top_f,
        top_k_candidates=args.top_k,
        top_p_pairs=args.top_p,
        top_a_angles=int(getattr(args, "top_a", 4)),
        snap_angle_tol_deg=args.snap_angle_tol_deg,
        stratified=stratified,
        steps_per_set=steps_per_set,
        seed=seed,
        device=args.device,
    )
    out = {"checkpoint_load": rep, "split": args.split, **diag}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_prep_stage2(args: argparse.Namespace) -> None:
    meta = prepare_stage2_vision_cache(
        stage1_data_dir=args.stage1_data_dir,
        omr_dir=args.omr_dir,
        out_dir=args.out_dir,
        ldraw_dir=getattr(args, "ldraw_dir", None),
        num_views=args.num_views,
        image_size=args.image_size,
        jpeg_quality=args.jpeg_quality,
        fov_deg=args.fov_deg,
        margin=args.margin,
        min_visible_px=args.min_visible_px,
        max_sets=args.max_sets,
        resume=not bool(getattr(args, "no_resume", False)),
        domain_rand_train=bool(getattr(args, "domain_rand_train", False)),
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_train_stage2(args: argparse.Namespace) -> None:
    from functools import partial
    import torch
    from torch.utils.data import DataLoader

    if bool(args.fp16) and bool(args.bf16):
        raise ValueError("Specify at most one of --fp16 or --bf16")
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    # Enable training-only Projection2D3DAuxHead (0 inference params) for multi-view 2D-3D grounding
    model = Creator2Model(cfg, include_aux_heads=True)
    s2_cfg = StageTrainConfig(
        device=args.device,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        proj_weight=args.proj_weight,
        vis_aux_weight=args.vis_aux_weight,
        image_aug=args.image_aug,
        freeze_mesh2token=args.freeze_mesh2token,
        vision_drop_prob=args.vision_drop_prob,
        color_meta_drop_prob=args.color_meta_drop_prob,
    )
    use_warmup = int(args.warmup_epochs) > 0
    trainer = Stage2VisionSFTTrainer(
        model,
        s2_cfg,
        freeze_shallow_vision=True,
        adapter_warmup=use_warmup,
        freeze_backbone=args.freeze_backbone,
        vision_backbone_lr=args.vision_backbone_lr,
        vision_chunk_size=args.vision_chunk_size,
        joint_muon_lr=args.joint_muon_lr,
        joint_adamw_lr=args.joint_adamw_lr,
        joint_vision_backbone_lr=args.joint_vision_backbone_lr,
    )

    start_epoch = 0
    start_global_step = 0
    start_phase2_step = None
    initial_best_score = -float("inf")
    if args.resume:
        rep = trainer.load_checkpoint(
            args.resume,
            restore_training_state=True,
            unfreeze_deep_vision_stages=args.unfreeze_deep_vision_stages,
            reset_optimizer=bool(getattr(args, "reset_optimizer_on_resume", False)),
            override_optimizer_hparams=True,
        )
        start_epoch = int(rep.get("epoch", 0))
        start_global_step = int(rep.get("global_step", 0))
        start_phase2_step = rep.get("phase2_start_step")
        initial_best_score = float(rep.get("best_score", -float("inf")))
        print(f"Resumed Stage 2 checkpoint: {json.dumps(rep)}")
    else:
        if args.vision_pretrained or args.vision_weights:
            vrep = trainer.load_pretrained_vision(
                model_name=args.vision_model_name,
                weights_path=args.vision_weights,
                strict_complete=True,
            )
            print(f"Loaded pretrained ConvNeXt-Pico vision backbone: {json.dumps(vrep)}")
        if args.init_stage1:
            rep = trainer.load_stage1_checkpoint(
                args.init_stage1,
                preserve_vision_backbone=bool(args.vision_pretrained or args.vision_weights),
            )
            print(f"Loaded Stage 1 checkpoint: {json.dumps(rep)}")

    print("[Stage 2A] loading part bank and view metadata", flush=True)
    # Share a single Stage1PartBank + views_meta + base train Stage1SequenceDataset across V=4/V=1
    # to avoid loading steps_train.pt twice (saves 1.5-4 GB RAM on 16 GB Windows machines!)
    shared_bank = Stage1PartBank.load(Path(args.stage1_data_dir) / "part_bank.pt")
    shared_vmeta = torch.load(
        Path(args.vision_cache_dir) / "views_meta.pt", map_location="cpu", weights_only=False
    )
    collate_fn = partial(collate_stage2_batch, e_vocab=shared_bank.e_vocab)
    print("[Stage 2A] loading steps_train.pt", flush=True)
    shared_train_base = Stage1SequenceDataset(
        args.stage1_data_dir,
        split="train",
        part_bank=shared_bank,
        max_local_parts=args.max_local_parts,
        hard_neg_prob=args.hard_neg_prob,
    )

    shared_img_cache: dict[str, torch.Tensor] | None = (
        {} if bool(getattr(args, "cache_images_ram", False)) else None
    )

    train_ds_v4 = Stage2VisionDataset(
        args.stage1_data_dir,
        args.vision_cache_dir,
        split="train",
        num_views=args.num_views,
        image_size=args.image_size,
        part_bank=shared_bank,
        views_meta=shared_vmeta,
        base_dataset=shared_train_base,
        max_local_parts=args.max_local_parts,
        hard_neg_prob=args.hard_neg_prob,
        se3_aug=args.se3_aug,
        wild_camera_drop_prob=args.wild_camera_drop_prob,
        cache_images_ram=shared_img_cache is not None,
        image_ram_cache=shared_img_cache,
    )
    train_loader_v4 = DataLoader(
        train_ds_v4,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    train_loader_v1 = None
    if args.mix_single_view and int(args.num_views) > 1:
        train_ds_v1 = Stage2VisionDataset(
            args.stage1_data_dir,
            args.vision_cache_dir,
            split="train",
            num_views=1,
            image_size=args.image_size,
            part_bank=shared_bank,
            views_meta=shared_vmeta,
            base_dataset=shared_train_base,
            max_local_parts=args.max_local_parts,
            hard_neg_prob=args.hard_neg_prob,
            se3_aug=args.se3_aug,
            wild_camera_drop_prob=args.wild_camera_drop_prob,
            cache_images_ram=shared_img_cache is not None,
            image_ram_cache=shared_img_cache,
        )
        train_loader_v1 = DataLoader(
            train_ds_v1,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )

    print("[Stage 2A] loading steps_val.pt", flush=True)
    val_ds = Stage2VisionDataset(
        args.stage1_data_dir,
        args.vision_cache_dir,
        split="val",
        num_views=args.num_views,
        image_size=args.image_size,
        part_bank=shared_bank,
        views_meta=shared_vmeta,
        max_local_parts=args.max_local_parts,
        hard_neg_prob=0.0,
        se3_aug=False,
        cache_images_ram=shared_img_cache is not None,
        image_ram_cache=shared_img_cache,
    )
    cache_mib = int(getattr(args, "context_cache_mib", 0))
    if cache_mib < 0 or (cache_mib and args.num_workers != 0):
        raise ValueError("Use nonnegative --context-cache-mib with --num-workers 0 to share cached contexts")
    if cache_mib:
        budget = cache_mib * 1024**2
        shared_train_base.enable_context_cache(budget * 4 // 5)
        val_ds.base.enable_context_cache(budget // 5)
    val_stratified = bool(getattr(args, "val_stratified", True))
    val_seed = int(getattr(args, "val_seed", 42))
    val_eval_ds: Any = val_ds
    val_unique_sets = len(val_ds._split_set_ids)
    if len(val_ds) > 0:
        val_limit = (
            int(args.val_max_batches) * int(args.batch_size)
            if args.val_max_batches is not None
            else None
        )
        if val_stratified:
            val_indices = select_stratified_stage2_indices(val_ds, max_samples=val_limit, seed=val_seed)
            val_unique_sets = len(
                {str(val_ds.base.steps[val_ds.valid_indices[i]]["set_id"]) for i in val_indices}
            )
            val_eval_ds = torch.utils.data.Subset(val_ds, val_indices)
        elif val_limit is not None:
            val_indices = list(range(min(len(val_ds), val_limit)))
            val_unique_sets = len(
                {str(val_ds.base.steps[val_ds.valid_indices[i]]["set_id"]) for i in val_indices}
            )
    print(f"[Stage 2A] train={len(train_ds_v4)} val={len(val_ds)} "
          f"val_eval={len(val_eval_ds)} ({val_unique_sets}/{len(val_ds._split_set_ids)} sets, "
          f"stratified={val_stratified}, seed={val_seed}) "
          f"context_cache={cache_mib} MiB image_cache={shared_img_cache is not None} "
          f"workers={args.num_workers}", flush=True)
    val_loader = (
        DataLoader(
            val_eval_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        if len(val_eval_ds) > 0
        else None
    )

    if val_loader is None or not len(train_loader_v4):
        raise ValueError("Stage 2 requires nonempty training and validation caches")
    validate_stage2_vision_aux_labels(
        [train_ds_v4, val_ds],
        vis_aux_weight=args.vis_aux_weight,
    )
    history = fit_stage2(
        trainer,
        train_loader_v4,
        train_loader_v1=train_loader_v1,
        val_loader=val_loader,
        warmup_epochs=args.warmup_epochs,
        joint_epochs=args.joint_epochs,
        unfreeze_all_vision_epoch=args.unfreeze_all_vision_epoch,
        unfreeze_deep_vision_stages=args.unfreeze_deep_vision_stages,
        num_loops=args.num_loops,
        out_dir=args.out_dir,
        warmup_lr_steps=args.warmup_lr_steps,
        joint_warmup_steps=args.joint_warmup_steps,
        single_view_prob=args.single_view_prob,
        use_thread_prefetch=bool(args.thread_prefetch and args.num_workers == 0),
        max_train_batches=args.max_train_batches,
        val_max_batches=args.val_max_batches,
        start_epoch=start_epoch,
        start_global_step=start_global_step,
        start_phase2_step=start_phase2_step,
        initial_best_score=initial_best_score,
        selection=rep["selection"] if args.resume else None,
        max_noimg_drop=args.max_noimg_drop,
        eval_wrong_image=bool(getattr(args, "eval_wrong_image", True)),
    )
    for row in history:
        print(json.dumps(row))


def cmd_eval_stage2_visual_lift(args: argparse.Namespace) -> None:
    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg, include_aux_heads=True)
    trainer = Stage2VisionSFTTrainer(
        model,
        StageTrainConfig(device=args.device, freeze_mesh2token=True, fp16=args.fp16, bf16=args.bf16),
        freeze_shallow_vision=False,
        adapter_warmup=False,
        vision_chunk_size=args.vision_chunk_size,
    )
    rep = trainer.load_checkpoint(args.ckpt)
    res = evaluate_stage2_visual_lift(
        trainer=trainer,
        stage1_data_dir=args.stage1_data_dir,
        vision_cache_dir=args.vision_cache_dir,
        split=args.split,
        num_views=args.num_views,
        image_size=args.image_size,
        batch_size=args.batch_size,
        max_local_parts=args.max_local_parts,
        num_loops=args.num_loops,
        max_batches=args.max_batches,
        cache_images_ram=bool(getattr(args, "cache_images_ram", False)),
        stratified=bool(getattr(args, "stratified", True)),
        seed=int(getattr(args, "seed", 42)),
    )
    out = {"checkpoint_load": rep, **res}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_demo_assemble(steps: int, out_jsonl: str | None) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    vocab = DynamicPartVocab(model.mesh2token)
    vocab.register_mesh("3001_brick_2x4", make_brick_mesh(2, 4, 3, name="3001_brick_2x4"))
    vocab.register_mesh("3003_brick_2x2", make_brick_mesh(2, 2, 3, name="3003_brick_2x2"))
    vocab.register_mesh("3020_plate_2x4", make_brick_mesh(2, 4, 1, name="3020_plate_2x4"))
    vocab.register_mesh("3069b_tile_1x2", make_brick_mesh(1, 2, 1, name="3069b_tile_1x2"))

    engine = Creator2AssemblyEngine(model=model, vocab=vocab)
    result = engine.assemble(num_steps=steps)
    print(f"Assembled {len(result.parts)} parts, emitted {len(result.actions)} AssemblyActionIR steps.")
    print(f"3D Critic scores [stability, parsimony, aesthetics]: {result.critic_scores}")
    if out_jsonl:
        path = engine.action_queue.export_jsonl(out_jsonl)
        print(f"Exported AssemblyActionIR JSONL to {path}")


def cmd_export_onnx(out_dir: str, int8: bool) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    bundle = export_creator2_onnx_bundle(model, out_dir)
    print(f"Exported FP32 ONNX bundle to {Path(out_dir).resolve()}")
    if int8:
        q_bundle = quantize_onnx_bundle_int8(bundle, Path(out_dir) / "int8")
        print(f"Exported INT8 ONNX bundle to {q_bundle.part_encoder.parent.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="creator-base", description="Creator 2 Foundation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Print exact module parameter budget breakdown")
    p_audit.add_argument("--config", type=str, default=None)

    p_s0 = sub.add_parser("smoke-stage0", help="Run synthetic Stage 0A Mesh2Token smoke training")
    p_s0.add_argument("--steps", type=int, default=3)

    p_s0b = sub.add_parser("smoke-stage0b", help="Run synthetic Stage 0B anchor & contact smoke training")
    p_s0b.add_argument("--steps", type=int, default=3)

    p_prep = sub.add_parser("prep-stage0b", help="Prepare zero-leakage 4-tier Stage 0B parts & OMR contact pairs")
    p_prep.add_argument("--ldraw-dir", type=str, required=True)
    p_prep.add_argument("--omr-dir", type=str, required=True)
    p_prep.add_argument("--out-dir", type=str, required=True)
    p_prep.add_argument("--splits-lock", type=str, default=None)
    p_prep.add_argument("--stage0a-split", type=str, default=None)
    p_prep.add_argument("--num-replay-queries", type=int, default=512)
    p_prep.add_argument("--voxel-resolution", type=int, default=64)
    p_prep.add_argument("--neg-ratio", type=float, default=0.5)
    p_prep.add_argument("--max-pairs-per-set", type=int, default=512)
    p_prep.add_argument("--max-sets", type=int, default=None)
    p_prep.add_argument("--unseen-part-val-fraction", type=float, default=0.08)
    p_prep.add_argument("--unseen-part-test-fraction", type=float, default=0.08)
    p_prep.add_argument("--drop-sets-with-excluded-parts", action="store_true")

    p_tr = sub.add_parser("train-stage0b", help="Train Stage 0B spatial port queries + pose-free compat + 3D contact")
    p_tr.add_argument("--data-dir", type=str, required=True)
    p_tr.add_argument("--out-dir", type=str, required=True)
    p_tr.add_argument("--init-stage0a", type=str, default=None)
    p_tr.add_argument("--config", type=str, default=None)
    p_tr.add_argument("--epochs", type=int, default=15)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--encoder-lr-scale", type=float, default=0.25)
    p_tr.add_argument("--freeze-encoder-epochs", type=float, default=0.25)
    p_tr.add_argument("--device", type=str, default="cuda")
    p_tr.add_argument("--fp16", action="store_true")
    p_tr.add_argument("--num-workers", type=int, default=0)
    p_tr.add_argument("--num-replay-queries", type=int, default=256)
    p_tr.add_argument("--occ-replay-weight", type=float, default=0.5)
    p_tr.add_argument("--udf-replay-weight", type=float, default=1.0)
    p_tr.add_argument("--min-geo-retention-iou", type=float, default=0.80)
    p_tr.add_argument(
        "--port-query-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Plan B dual-branch mode: query Mesh2Token 33 spatial latents at exact 3D ports (default: True)",
    )
    p_tr.add_argument("--port-pos-jitter-mm", type=float, default=0.25)
    p_tr.add_argument("--port-normal-jitter-deg", type=float, default=2.0)
    p_tr.add_argument("--port-type-weight", type=float, default=1.0)
    p_tr.add_argument("--contact-pos-weight", type=float, default=16.0)
    p_tr.add_argument("--contact-distance-scale-mm", type=float, default=0.0)
    p_tr.add_argument("--compat-weight", type=float, default=1.0)
    p_tr.add_argument("--geo-retention-cache", type=str, default=None)

    p_ev = sub.add_parser("eval-stage0b", help="Run 4-tier calibrated Stage 0B + geometry retention evaluation")
    p_ev.add_argument("--ckpt", type=str, required=True)
    p_ev.add_argument("--data-dir", type=str, required=True)
    p_ev.add_argument("--config", type=str, default=None)
    p_ev.add_argument("--batch-size", type=int, default=32)
    p_ev.add_argument("--device", type=str, default="cuda")
    p_ev.add_argument("--num-replay-queries", type=int, default=256)
    p_ev.add_argument(
        "--port-query-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate using Plan B spatial port queries (default: True)",
    )
    p_ev.add_argument("--contact-distance-scale-mm", type=float, default=0.0)
    p_ev.add_argument("--geo-retention-cache", type=str, default=None)
    p_ev.add_argument("--include-test", action="store_true")
    p_ev.add_argument("--out-json", type=str, default=None)

    p_ep = sub.add_parser("eval-epart", help="Measure 448D e_part cross-view retrieval Top-1/Top-5/MRR")
    p_ep.add_argument("--ckpt", type=str, required=True)
    p_ep.add_argument("--parts-cache", type=str, required=True)
    p_ep.add_argument("--config", type=str, default=None)
    p_ep.add_argument("--device", type=str, default="cuda")
    p_ep.add_argument("--max-parts", type=int, default=None)

    p_rep = sub.add_parser(
        "repartition-stage0b",
        help="Re-split an existing Stage 0B cache with strict zero set overlap and zero cross-stage leakage",
    )
    p_rep.add_argument("--data-dir", type=str, required=True)
    p_rep.add_argument("--out-dir", type=str, default=None)
    p_rep.add_argument("--splits-lock", type=str, default=None)
    p_rep.add_argument("--stage0a-split", type=str, default=None)
    p_rep.add_argument("--val-fraction", type=float, default=0.10)
    p_rep.add_argument("--test-fraction", type=float, default=0.05)
    p_rep.add_argument("--unseen-part-val-fraction", type=float, default=0.08)
    p_rep.add_argument("--unseen-part-test-fraction", type=float, default=0.08)
    p_rep.add_argument("--seed", type=int, default=42)

    p_ps1 = sub.add_parser(
        "prep-stage1",
        help="Pre-encode Stage 0B part bank & extract leak-free Stage 1 OMR assembly sequences",
    )
    p_ps1.add_argument("--omr-dir", type=str, required=True)
    p_ps1.add_argument("--parts-cache", type=str, required=True)
    p_ps1.add_argument("--stage0b-ckpt", type=str, required=True)
    p_ps1.add_argument("--out-dir", type=str, required=True)
    p_ps1.add_argument("--config", type=str, default=None)
    p_ps1.add_argument("--splits-lock", type=str, default=None)
    p_ps1.add_argument("--stage0b-meta", type=str, default=None)
    p_ps1.add_argument("--ldraw-dir", type=str, default=None)
    p_ps1.add_argument("--connector-dir", type=str, default=None)
    p_ps1.add_argument(
        "--allow-unassigned-sets",
        action="store_true",
        help="Also include OMR sets not listed in Stage 0B metadata.json (default: strict inheritance only)",
    )
    p_ps1.add_argument(
        "--filter-l0-physics",
        action="store_true",
        help="Audit raw L0 OMR poses against PhysicsVerifier and drop dirty CAD-overlapping steps from train",
    )
    p_ps1.add_argument("--device", type=str, default="cuda")
    p_ps1.add_argument("--max-sets", type=int, default=None)
    p_ps1.add_argument("--max-steps-per-set", type=int, default=128)
    p_ps1.add_argument("--max-prior-parts", type=int, default=96)
    p_ps1.add_argument("--seed", type=int, default=42)

    p_ts1 = sub.add_parser(
        "train-stage1",
        help="Train Stage 1 20.7M Backbone + ActionHeads with frozen Stage 0B Mesh2Token",
    )
    p_ts1.add_argument("--data-dir", type=str, required=True)
    p_ts1.add_argument("--out-dir", type=str, required=True)
    p_ts1.add_argument("--init-stage0b", type=str, default=None)
    p_ts1.add_argument("--resume", type=str, default=None)
    p_ts1.add_argument("--config", type=str, default=None)
    p_ts1.add_argument("--epochs", type=int, default=10)
    p_ts1.add_argument("--batch-size", type=int, default=8)
    p_ts1.add_argument("--grad-accum-steps", type=int, default=4)
    p_ts1.add_argument("--muon-lr", type=float, default=1e-2)
    p_ts1.add_argument("--adamw-lr", type=float, default=3e-4)
    p_ts1.add_argument("--num-loops", type=int, default=2)
    p_ts1.add_argument("--stochastic-recurrence", action="store_true", help="Sample R in {1..4} per training step")
    p_ts1.add_argument("--deep-supervision-weight", type=float, default=0.0, help="Auxiliary R=1 loss weight when R>1")
    p_ts1.add_argument("--yaw-aug", action="store_true", help="Random 90-deg Y-axis rotation augmentation (4x data)")
    p_ts1.add_argument("--max-local-parts", type=int, default=32)
    p_ts1.add_argument("--hard-neg-prob", type=float, default=0.25)
    p_ts1.add_argument(
        "--freeze-mesh2token",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze Stage 0B Mesh2Token weights during Stage 1 to lock geometry IoU (default: True)",
    )
    p_ts1.add_argument("--device", type=str, default="cuda")
    p_ts1.add_argument("--fp16", action="store_true")
    p_ts1.add_argument("--bf16", action="store_true")
    p_ts1.add_argument("--gradient-checkpointing", action="store_true")
    p_ts1.add_argument("--context-cache-mib", type=int, default=0)
    p_ts1.add_argument("--num-workers", type=int, default=0)

    p_r1 = sub.add_parser(
        "eval-stage1-rollout",
        help="Run pose-free 20-50 step closed-loop autonomous assembly rollout benchmark",
    )
    p_r1.add_argument("--ckpt", type=str, required=True)
    p_r1.add_argument("--part-bank", type=str, required=True)
    p_r1.add_argument("--ldraw-dir", type=str, default=None)
    p_r1.add_argument("--connector-dir", type=str, default=None)
    p_r1.add_argument("--config", type=str, default=None)
    p_r1.add_argument("--episodes", type=int, default=5)
    p_r1.add_argument("--episode-start", type=int, default=0, help="Zero-based first episode ID for replay or resume")
    p_r1.add_argument("--max-model-candidates", type=int, help="Stop an episode on model search budget exhaustion")
    p_r1.add_argument("--trace-steps", action="store_true", help="Write step and candidate timings under --export-dir")
    p_r1.add_argument("--steps", type=int, default=30)
    p_r1.add_argument("--num-loops", type=int, default=2)
    p_r1.add_argument("--top-k", type=int, default=4)
    p_r1.add_argument("--top-f", type=int, default=3)
    p_r1.add_argument("--top-p", type=int, default=4)
    p_r1.add_argument(
        "--top-a",
        type=int,
        default=1,
        help="Base pure-model angle_mode Top-A candidates per port pair (default: 1)",
    )
    p_r1.add_argument("--occupied-port-penalty", type=float, default=8.0)
    p_r1.add_argument("--incompatible-pair-penalty", type=float, default=12.0)
    p_r1.add_argument(
        "--adaptive-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adaptively expand pure-model search (Angle/Pair first, then Focus/Vocab) when base tier stalls (default: True)",
    )
    p_r1.add_argument("--adaptive-max-f", type=int, default=6)
    p_r1.add_argument("--adaptive-max-k", type=int, default=8)
    p_r1.add_argument("--adaptive-max-p", type=int, default=16)
    p_r1.add_argument(
        "--adaptive-max-a",
        type=int,
        default=4,
        help="Maximum pure-model angle_mode Top-A candidates during adaptive expansion (default: 4)",
    )
    p_r1.add_argument(
        "--vocab-repeat-penalty",
        type=float,
        default=0.0,
        help="Optional recency logit penalty per repeat in last W placed parts (default: 0.0, off)",
    )
    p_r1.add_argument(
        "--vocab-repeat-window",
        type=int,
        default=8,
        help="Trailing window of placed parts for --vocab-repeat-penalty (default: 8)",
    )
    p_r1.add_argument(
        "--vocab-temperature",
        type=float,
        default=0.0,
        help="Optional Gumbel-Top-K vocab sampling temperature (default: 0.0, deterministic argmax)",
    )
    p_r1.add_argument(
        "--buildable-seeds-only",
        action="store_true",
        help="Filter the original episode cohort without replacements. Omit for both raw and buildable rates.",
    )
    p_r1.add_argument("--seed", type=int, default=42)
    p_r1.add_argument(
        "--require-compatible-contact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require at least one compatible mechanical port connection on a physical supporting part (default: True)",
    )
    p_r1.add_argument("--max-consecutive-stalls", type=int, default=3)
    p_r1.add_argument(
        "--compliance-settling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bounded <=5 deg local mechanical compliance settling on model-chosen port pairs (default: True)",
    )
    p_r1.add_argument("--strict-only", action="store_true", help="Skip the separate fallback-assisted run")
    p_r1.add_argument("--settling-max-angle-deg", type=float, default=5.0)
    p_r1.add_argument("--max-vocab-parts", type=int, default=None)
    p_r1.add_argument(
        "--vocab-order",
        type=str,
        default="freq",
        choices=["freq", "alpha"],
        help="Order for --max-vocab-parts truncation and seed cycling (default: freq using steps_train.pt if present)",
    )
    p_r1.add_argument(
        "--freq-steps",
        type=str,
        default=None,
        help="Optional path to steps_*.pt for --vocab-order freq (default: <part-bank-dir>/steps_train.pt)",
    )
    p_r1.add_argument("--device", type=str, default="cuda")
    p_r1.add_argument("--export-dir", type=str, default=None)
    p_r1.add_argument("--out-json", type=str, default=None)

    p_d1 = sub.add_parser(
        "diagnose-stage1-pose",
        help="Run 5-level controlled OMR pose-replay diagnostic (L0 raw -> L1 GT -> L2 pose/angles -> L3 pair -> L4 full model)",
    )
    p_d1.add_argument("--ckpt", type=str, required=True)
    p_d1.add_argument("--data-dir", type=str, required=True)
    p_d1.add_argument("--omr-dir", type=str, default=None)
    p_d1.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p_d1.add_argument("--ldraw-dir", type=str, default=None)
    p_d1.add_argument("--connector-dir", type=str, default=None)
    p_d1.add_argument("--config", type=str, default=None)
    p_d1.add_argument("--max-steps", type=int, default=64)
    p_d1.add_argument("--num-loops", type=int, default=1)
    p_d1.add_argument("--top-f", type=int, default=3)
    p_d1.add_argument("--top-k", type=int, default=4)
    p_d1.add_argument("--top-p", type=int, default=4)
    p_d1.add_argument("--top-a", type=int, default=4)
    p_d1.add_argument("--snap-angle-tol-deg", type=float, default=10.0)
    p_d1.add_argument(
        "--stratified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample steps round-robin across all OMR sets instead of taking the first N steps sequentially (default: True)",
    )
    p_d1.add_argument(
        "--steps-per-set",
        type=int,
        default=None,
        help="Optional maximum steps sampled per set when --stratified is enabled",
    )
    p_d1.add_argument("--seed", type=int, default=42)
    p_d1.add_argument("--device", type=str, default="cpu")
    p_d1.add_argument("--out-json", type=str, default=None)

    p_ps2 = sub.add_parser(
        "prep-stage2",
        help="Offline render multi-view 640x640 target images + Z-buffer occlusion GT inheriting Stage 1 splits",
    )
    p_ps2.add_argument("--stage1-data-dir", type=str, required=True)
    p_ps2.add_argument("--omr-dir", type=str, required=True)
    p_ps2.add_argument("--out-dir", type=str, required=True)
    p_ps2.add_argument("--ldraw-dir", type=str, default=None)
    p_ps2.add_argument("--num-views", type=int, default=6)
    p_ps2.add_argument("--image-size", type=int, default=640)
    p_ps2.add_argument("--jpeg-quality", type=int, default=95)
    p_ps2.add_argument("--fov-deg", type=float, default=40.0)
    p_ps2.add_argument("--margin", type=float, default=1.28)
    p_ps2.add_argument("--min-visible-px", type=int, default=12)
    p_ps2.add_argument("--max-sets", type=int, default=None)
    p_ps2.add_argument("--domain-rand-train", action="store_true")
    p_ps2.add_argument("--no-resume", action="store_true")
    p_ps2.add_argument("--seed", type=int, default=42)

    p_ts2 = sub.add_parser(
        "train-stage2",
        help="Train Stage 2A Multimodal Vision SFT (Phase 1 warmup -> Phase 2 discriminative-LR joint)",
    )
    p_ts2.add_argument("--stage1-data-dir", type=str, required=True)
    p_ts2.add_argument("--vision-cache-dir", type=str, required=True)
    p_ts2.add_argument("--out-dir", type=str, required=True)
    source = p_ts2.add_mutually_exclusive_group(required=True)
    source.add_argument("--init-stage1", type=str)
    source.add_argument("--resume", type=str)
    p_ts2.add_argument(
        "--reset-optimizer-on-resume",
        action="store_true",
        help="Re-initialize optimizer/scaler & Phase 2 warmup when resuming (keeps weights + Stage 1 baseline)",
    )
    p_ts2.add_argument("--max-noimg-drop", type=float, default=0.02,
                       help="Maximum absolute drop per blind task from Stage 1 (0.02 = 2 percentage points)")
    p_ts2.add_argument("--config", type=str, default=None)
    p_ts2.add_argument(
        "--vision-pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load pretrained ConvNeXt-Pico weights via timm (default: True)",
    )
    p_ts2.add_argument("--vision-weights", type=str, default=None)
    p_ts2.add_argument("--vision-model-name", type=str, default="convnext_pico")
    p_ts2.add_argument("--warmup-epochs", type=int, default=2)
    p_ts2.add_argument("--joint-epochs", type=int, default=5)
    p_ts2.add_argument("--unfreeze-all-vision-epoch", type=int, default=None)
    p_ts2.add_argument("--unfreeze-deep-vision-stages", type=int, default=2)
    p_ts2.add_argument("--num-views", type=int, default=4)
    p_ts2.add_argument("--image-size", type=int, default=640)
    p_ts2.add_argument("--batch-size", type=int, default=4)
    p_ts2.add_argument("--grad-accum-steps", type=int, default=8)
    p_ts2.add_argument("--muon-lr", type=float, default=1e-2)
    p_ts2.add_argument("--adamw-lr", type=float, default=3e-4)
    p_ts2.add_argument("--vision-backbone-lr", type=float, default=6e-5)
    p_ts2.add_argument(
        "--joint-muon-lr",
        type=float,
        default=8e-4,
        help="Phase 2 joint fine-tuning base LR for Muon backbone matrices (default: 8e-4)",
    )
    p_ts2.add_argument(
        "--joint-adamw-lr",
        type=float,
        default=5e-5,
        help="Phase 2 joint fine-tuning base LR for AdamW heads/adapters (default: 5e-5)",
    )
    p_ts2.add_argument(
        "--joint-vision-backbone-lr",
        type=float,
        default=3e-5,
        help="Phase 2 joint fine-tuning base LR for deep pretrained ConvNeXt stages (default: 3e-5)",
    )
    p_ts2.add_argument("--warmup-lr-steps", type=int, default=300)
    p_ts2.add_argument(
        "--joint-warmup-steps",
        type=int,
        default=500,
        help="Independent linear LR warmup steps upon Phase 2 unfreeze (default: 500)",
    )
    p_ts2.add_argument("--weight-decay", type=float, default=0.05)
    p_ts2.add_argument("--label-smoothing", type=float, default=0.05)
    p_ts2.add_argument(
        "--proj-weight",
        type=float,
        default=0.1,
        help="Weight on 2D-3D projection auxiliary head (default: 0.1)",
    )
    p_ts2.add_argument(
        "--vis-aux-weight",
        type=float,
        default=0.5,
        help="Weight on non-cheatable pure-vision BoW/color/3D-bbox aux heads (default: 0.5)",
    )
    p_ts2.add_argument(
        "--image-aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable GPU-side geometry-preserving photometric jitter + Random Erasing (default: True)",
    )
    p_ts2.add_argument("--num-loops", type=int, default=2)
    p_ts2.add_argument("--max-local-parts", type=int, default=32)
    p_ts2.add_argument("--hard-neg-prob", type=float, default=0.25)
    p_ts2.add_argument("--vision-drop-prob", type=float, default=0.25)
    p_ts2.add_argument(
        "--mix-single-view",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mix V=1 single-view batches into a single-pass V=4 epoch (default: True)",
    )
    p_ts2.add_argument(
        "--single-view-prob",
        type=float,
        default=0.25,
        help="Probability of sampling a V=1 batch when --mix-single-view is enabled (default: 0.25)",
    )
    p_ts2.add_argument(
        "--se3-aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Jointly rotate/translate 3D world pose & camera extrinsics in SE(3) (default: True)",
    )
    p_ts2.add_argument("--wild-camera-drop-prob", type=float, default=0.15)
    p_ts2.add_argument(
        "--freeze-mesh2token",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep Stage 0B Mesh2Token frozen during Stage 2 (default: True)",
    )
    p_ts2.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep 20.9M Stage 1B Backbone & non-vocab heads frozen in Phase 2 while unfreezing deep ConvNeXt + VocabColorHead.vis_xattn (default: False)",
    )
    p_ts2.add_argument(
        "--color-meta-drop-prob",
        type=float,
        default=0.0,
        help="Probability of zeroing local_meta[:,0:8] color one-hots on image-present training samples (default: 0.0)",
    )
    p_ts2.add_argument("--device", type=str, default="cuda")
    p_ts2.add_argument("--fp16", action="store_true")
    p_ts2.add_argument("--bf16", action="store_true")
    p_ts2.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable ConvNeXt-Pico & Backbone gradient checkpointing for 12 GB VRAM safety (default: True)",
    )
    p_ts2.add_argument("--vision-chunk-size", type=int, default=4)
    p_ts2.add_argument("--num-workers", type=int, default=0)
    p_ts2.add_argument(
        "--thread-prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use zero-RAM-duplication background thread prefetcher when num_workers=0 (default: True)",
    )
    p_ts2.add_argument(
        "--cache-images-ram",
        action="store_true",
        help="Cache decoded unique JPEGs as compact uint8 tensors in RAM and normalize on GPU (ideal for >=32 GB RAM hosts)",
    )
    p_ts2.add_argument("--context-cache-mib", type=int, default=0,
                       help="CPU context cache budget in MiB, 80/20 train/val. Requires --num-workers 0.")
    p_ts2.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Optional cap on training batches per epoch (for rapid A/B visual lift verification)",
    )
    p_ts2.add_argument("--val-max-batches", type=int, default=None)
    p_ts2.add_argument(
        "--val-stratified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic cross-set stratified validation sampling covering all val sets evenly (default: True)",
    )
    p_ts2.add_argument(
        "--val-seed",
        type=int,
        default=42,
        help="Deterministic seed for cross-set stratified validation sampling (default: 42)",
    )
    p_ts2.add_argument(
        "--eval-wrong-image",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate matched wrong-image distractor pass each epoch to log val_wrong_img_lift_* (default: True)",
    )

    p_ev2 = sub.add_parser(
        "eval-stage2-visual-lift",
        help="Run Visual Lift audit (true / no-image / camera-only / random / same-palette / geom-broken)",
    )
    p_ev2.add_argument("--ckpt", type=str, required=True)
    p_ev2.add_argument("--stage1-data-dir", type=str, required=True)
    p_ev2.add_argument("--vision-cache-dir", type=str, required=True)
    p_ev2.add_argument("--split", type=str, default="val", choices=["val", "test"])
    p_ev2.add_argument("--config", type=str, default=None)
    p_ev2.add_argument("--num-views", type=int, default=4)
    p_ev2.add_argument("--image-size", type=int, default=640)
    p_ev2.add_argument("--batch-size", type=int, default=4)
    p_ev2.add_argument("--max-local-parts", type=int, default=32)
    p_ev2.add_argument("--num-loops", type=int, default=2)
    p_ev2.add_argument("--max-batches", type=int, default=None)
    p_ev2.add_argument(
        "--stratified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic cross-set stratified sampling matching train-stage2 --val-stratified (default: True)",
    )
    p_ev2.add_argument("--seed", type=int, default=42)
    p_ev2.add_argument("--vision-chunk-size", type=int, default=4)
    p_ev2.add_argument(
        "--cache-images-ram",
        action="store_true",
        help="Cache decoded unique JPEGs as compact uint8 tensors in RAM and normalize on GPU",
    )
    p_ev2.add_argument("--device", type=str, default="cuda")
    p_ev2.add_argument("--fp16", action="store_true")
    p_ev2.add_argument("--bf16", action="store_true")
    p_ev2.add_argument("--out-json", type=str, default=None)

    p_demo = sub.add_parser("demo-assemble", help="Run end-to-end verified assembly demo & IR output")
    p_demo.add_argument("--steps", type=int, default=6)
    p_demo.add_argument("--out-jsonl", type=str, default=None)

    p_exp = sub.add_parser("export-onnx", help="Export 4 split ONNX packages (+ optional INT8)")
    p_exp.add_argument("--out-dir", type=str, default="exports/onnx")
    p_exp.add_argument("--int8", action="store_true")

    args = parser.parse_args()
    if args.command == "audit":
        cmd_audit(args.config)
    elif args.command == "smoke-stage0":
        cmd_smoke_stage0(args.steps)
    elif args.command == "smoke-stage0b":
        cmd_smoke_stage0b(args.steps)
    elif args.command == "prep-stage0b":
        cmd_prep_stage0b(args)
    elif args.command == "repartition-stage0b":
        cmd_repartition_stage0b(args)
    elif args.command == "train-stage0b":
        cmd_train_stage0b(args)
    elif args.command == "eval-stage0b":
        cmd_eval_stage0b(args)
    elif args.command == "eval-epart":
        cmd_eval_epart(args)
    elif args.command == "prep-stage1":
        cmd_prep_stage1(args)
    elif args.command == "train-stage1":
        cmd_train_stage1(args)
    elif args.command == "eval-stage1-rollout":
        cmd_eval_stage1_rollout(args)
    elif args.command == "diagnose-stage1-pose":
        cmd_diagnose_stage1_pose(args)
    elif args.command == "prep-stage2":
        cmd_prep_stage2(args)
    elif args.command == "train-stage2":
        cmd_train_stage2(args)
    elif args.command == "eval-stage2-visual-lift":
        cmd_eval_stage2_visual_lift(args)
    elif args.command == "demo-assemble":
        cmd_demo_assemble(args.steps, args.out_jsonl)
    elif args.command == "export-onnx":
        cmd_export_onnx(args.out_dir, args.int8)


if __name__ == "__main__":
    main()
