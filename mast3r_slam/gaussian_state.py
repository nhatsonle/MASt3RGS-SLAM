def create_gaussian_shared_state(manager):
    return {
        "mapper_alive": manager.Value("i", 0),
        "num_gaussians": manager.Value("i", 0),
        "active_gaussians": manager.Value("i", 0),
        "culled_gaussians": manager.Value("i", 0),
        "soft_prune_candidates": manager.Value("i", 0),
        "train_steps": manager.Value("i", 0),
        "prune_events": manager.Value("i", 0),
        "last_loss": manager.Value("d", -1.0),
        "alpha_p50": manager.Value("d", 0.0),
        "alpha_p90": manager.Value("d", 0.0),
        "scale_p50": manager.Value("d", 0.0),
        "scale_p90": manager.Value("d", 0.0),
    }
